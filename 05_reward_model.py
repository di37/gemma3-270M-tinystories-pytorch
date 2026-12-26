"""Stage 5: train a reward model on automatically built preference pairs.

Reward model = SFT backbone + Linear(emb_dim, 1) on the last real token. For every Instruct record,
chosen = its own story; rejected = another record's story, the story cut short, or the story's
sentences shuffled (config "rejection_mix"). Loss: -log sigmoid(score(chosen) - score(rejected)).

Usage:  python 05_reward_model.py
        python 05_reward_model.py --max_steps 20 --limit 200 --device cpu      (quick smoke run)
"""
import random
import time
from collections import defaultdict

import torch

from alignment.checkpoints import load_lm, save_reward_model
from alignment.instruct import data_file, get_tokenizer, load_records
from alignment.preferences import build_pairs, collate_pairs, encode_pair
from alignment.reward_model import RewardModel, bradley_terry_loss
from alignment.runtime import base_parser, capped, load_stage_config, resolve_runtime, seed_everything
from alignment.sft_data import iterate_batches
from training.lr_schedule import build_lr_scheduler
from training.run_logger import RunLogger


def parse_args():
    parser = base_parser("reward", __doc__.splitlines()[0])
    parser.add_argument("--sft", default="data/models/sft_model.pt", help="initialise the backbone from here")
    parser.add_argument("--out", default="data/models/reward_model.pt")
    parser.add_argument("--train_file", default=None)
    parser.add_argument("--valid_file", default=None)
    return parser.parse_args()


def make_pairs(path, cfg, limit, skip, seed, enc, max_len):
    """Records -> preference pairs -> token ids. Returns [(chosen_ids, rejected_ids, kind), ...]."""
    records = load_records(path, limit=limit, skip=skip)
    pairs = build_pairs(records, random.Random(seed), cfg["rejection_mix"])
    encoded = [(encode_pair(enc, p, max_len), p["kind"]) for p in pairs]
    kept = [(ids[0], ids[1], kind) for ids, kind in encoded if ids is not None]
    print(f"[data] {path}: {len(kept)} pairs ({len(pairs) - len(kept)} longer than {max_len} tokens dropped)")
    return kept


def score_pairs(rm, items, rt):
    """(B,) chosen scores and (B,) rejected scores for a list of pairs."""
    ids, mask = collate_pairs([(c, r) for c, r, _ in items])
    with rt.ctx:
        scores = rm(ids.to(rt.device), mask.to(rt.device))
    return scores[:len(items)], scores[len(items):]


@torch.no_grad()
def evaluate(rm, pairs, batch_size, rt):
    """Held-out pairwise accuracy (chosen scored above rejected), overall and per rejection type."""
    rm.eval()
    correct, total = defaultdict(int), defaultdict(int)
    for start in range(0, len(pairs), batch_size):
        items = pairs[start:start + batch_size]
        chosen, rejected = score_pairs(rm, items, rt)
        for (_, _, kind), win in zip(items, (chosen > rejected).tolist()):
            for key in (kind, "all"):
                correct[key] += int(win)
                total[key] += 1
    rm.train()
    return {key: correct[key] / total[key] for key in sorted(total)}


def format_accuracy(acc):
    return " | ".join(f"{k} {v:.3f}" for k, v in acc.items())


def train(rm, train_pairs, eval_pairs, cfg, args, rt, run):
    total_steps = capped(len(train_pairs) // cfg["batch_size"] * cfg["epochs"], args.max_steps)
    if total_steps < 1:
        raise SystemExit(f"need at least batch_size={cfg['batch_size']} training pairs, got {len(train_pairs)}")
    optimizer = torch.optim.AdamW(rm.parameters(), lr=cfg["learning_rate"], betas=(0.9, 0.95),
                                  weight_decay=cfg["weight_decay"])
    warmup = min(cfg["warmup_steps"], max(1, total_steps // 10))
    scheduler, _ = build_lr_scheduler(optimizer, cfg["learning_rate"], cfg["min_lr"], warmup, total_steps, 1)
    batches = iterate_batches(train_pairs, cfg["batch_size"], cfg["seed"], epochs=cfg["epochs"])
    start, tokens, acc = time.perf_counter(), 0, None
    for step, items in zip(range(1, total_steps + 1), batches):
        chosen, rejected = score_pairs(rm, items, rt)
        loss = bradley_terry_loss(chosen, rejected)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(rm.parameters(), cfg["grad_clip"])
        optimizer.step()
        scheduler.step()
        tokens += sum(len(c) + len(r) for c, r, _ in items)
        batch_acc = float((chosen > rejected).float().mean())
        run.log({"loss": float(loss.detach()), "batch_accuracy": batch_acc}, step=step)
        if step % 10 == 0 or step == 1:
            print(f"step {step}/{total_steps} | loss {float(loss.detach()):.4f} | batch accuracy {batch_acc:.2f} "
                  f"| margin {float((chosen - rejected).detach().mean()):.3f} "
                  f"| {tokens / (time.perf_counter() - start):,.0f} tokens/s", flush=True)
        if step % cfg["eval_interval"] == 0 or step == total_steps:
            acc = evaluate(rm, eval_pairs, cfg["batch_size"], rt)
            run.log({f"eval_accuracy_{k}": v for k, v in acc.items()}, step=step)
            print(f"step {step}: held-out accuracy {format_accuracy(acc)}", flush=True)
    return acc, total_steps


def main():
    args = parse_args()
    cfg = load_stage_config(args.config)
    rt = resolve_runtime(args.device)
    seed_everything(cfg["seed"])
    backbone, model_config, _ = load_lm(args.sft, args.model_config, what="SFT model")
    rm = RewardModel(backbone).to(rt.device)
    max_len = min(cfg["max_len"], model_config["context_length"])
    enc = get_tokenizer()
    train_pairs = make_pairs(data_file(args.train_file or cfg["train_file"], "train"), cfg,
                             capped(cfg["num_train_pairs"], args.limit), cfg["train_skip"], cfg["seed"], enc, max_len)
    eval_pairs = make_pairs(data_file(args.valid_file or cfg["valid_file"], "valid"), cfg,
                            capped(cfg["num_eval_pairs"], args.limit), 0, cfg["seed"] + 1, enc, max_len)
    before = evaluate(rm, eval_pairs, cfg["batch_size"], rt)
    print(f"step 0: held-out accuracy {format_accuracy(before)} (untrained head)", flush=True)

    with RunLogger(backend=cfg["logger"], project="gemma3-reward-model", config=cfg, log_path=cfg["log_path"]) as run:
        accuracy, steps = train(rm, train_pairs, eval_pairs, cfg, args, rt, run)

    save_reward_model(args.out, rm, model_config, accuracy=accuracy, accuracy_before=before, steps=steps)
    print(f"[saved] {args.out} (held-out accuracy {accuracy['all']:.3f}, was {before['all']:.3f})")


if __name__ == "__main__":
    main()
