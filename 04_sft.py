"""Stage 4: supervised fine-tuning (SFT) on TinyStories-Instruct.

Teaches the pre-trained model to follow our prompt template:

    Write a story.
    Words: <required words>
    Features: <e.g. Dialogue, BadEnding>
    Summary: <one sentence>
    Story: <the model writes the story here and ends it with <|endoftext|>>

Usage:  python 04_sft.py                      (full run, config/sft_config.json)
        python 04_sft.py --max_steps 20 --limit 200 --device cpu      (quick smoke run)
"""
import math
import time

import torch

from alignment.checkpoints import load_pretrained, save_lm
from alignment.instruct import data_file, get_tokenizer, load_records
from alignment.runtime import base_parser, capped, load_stage_config, resolve_runtime, seed_everything
from alignment.sft_data import collate_sft, encode_examples, iterate_batches, sft_loss
from training.lr_schedule import build_lr_scheduler
from training.run_logger import RunLogger


def parse_args():
    parser = base_parser("sft", __doc__.splitlines()[0])
    parser.add_argument("--init", default="data/models/best_model_params.pt", help="pre-trained weights (02)")
    parser.add_argument("--out", default="data/models/sft_model.pt")
    parser.add_argument("--train_file", default=None, help="default: the config's train_file (downloaded if missing)")
    parser.add_argument("--valid_file", default=None)
    return parser.parse_args()


def load_examples(cfg, args, enc, max_len):
    train_path = data_file(args.train_file or cfg["train_file"], "train")
    valid_path = data_file(args.valid_file or cfg["valid_file"], "valid")
    n_train = capped(cfg["num_train_examples"], args.limit)
    n_eval = capped(cfg["num_eval_examples"], args.limit)
    train, dropped_t = encode_examples(enc, load_records(train_path, limit=n_train), max_len)
    valid, dropped_v = encode_examples(enc, load_records(valid_path, limit=n_eval), max_len)
    print(f"[data] train {len(train)} examples ({dropped_t} longer than {max_len} tokens dropped), "
          f"eval {len(valid)} ({dropped_v} dropped)")
    return train, valid


@torch.no_grad()
def evaluate(model, examples, batch_size, rt):
    """Token-weighted mean response loss over the eval set."""
    model.eval()
    total, count = 0.0, 0
    for start in range(0, len(examples), batch_size):
        ids, labels = collate_sft(examples[start:start + batch_size])
        ids, labels = ids.to(rt.device), labels.to(rt.device)
        with rt.ctx:
            logits, _ = model(ids)
        n = int((labels[:, 1:] != -100).sum())
        total += float(sft_loss(logits, labels)) * n
        count += n
    model.train()
    return total / max(count, 1)


def train_step(model, optimizer, scheduler, batch, cfg, rt):
    """One optimizer update. Returns (loss, grad_norm, number of real tokens in the batch)."""
    ids, labels = (t.to(rt.device) for t in collate_sft(batch))
    with rt.ctx:
        logits, _ = model(ids)
    loss = sft_loss(logits, labels)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])
    optimizer.step()
    scheduler.step()
    return float(loss.detach()), float(grad_norm), sum(len(x) for x, _ in batch)


def make_optimizer(model, cfg, total_steps):
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["learning_rate"], betas=(0.9, 0.95),
                                  weight_decay=cfg["weight_decay"])
    warmup = min(cfg["warmup_steps"], max(1, total_steps // 10))   # short smoke runs still decay
    scheduler, _ = build_lr_scheduler(optimizer, cfg["learning_rate"], cfg["min_lr"], warmup, total_steps, 1)
    return optimizer, scheduler


def train(model, train_set, valid_set, cfg, args, rt, run):
    steps_per_epoch = len(train_set) // cfg["batch_size"]
    total_steps = capped(steps_per_epoch * cfg["epochs"], args.max_steps)
    if total_steps < 1:
        raise SystemExit(f"need at least batch_size={cfg['batch_size']} training examples, got {len(train_set)}")
    optimizer, scheduler = make_optimizer(model, cfg, total_steps)
    history, tokens, start = [], 0, time.perf_counter()
    batches = iterate_batches(train_set, cfg["batch_size"], cfg["seed"], epochs=math.ceil(cfg["epochs"]))
    for step, batch in zip(range(1, total_steps + 1), batches):
        loss, grad_norm, n_tok = train_step(model, optimizer, scheduler, batch, cfg, rt)
        tokens += n_tok
        tok_s = tokens / (time.perf_counter() - start)
        run.log({"train_loss": loss, "grad_norm": grad_norm, "lr": scheduler.get_last_lr()[0]}, step=step)
        if step % 10 == 0 or step == 1:
            print(f"step {step}/{total_steps} | loss {loss:.4f} | lr {scheduler.get_last_lr()[0]:.2e} "
                  f"| grad_norm {grad_norm:.2f} | {tok_s:,.0f} tokens/s", flush=True)
        if step % cfg["eval_interval"] == 0 or step == total_steps:
            eval_loss = evaluate(model, valid_set, cfg["batch_size"], rt)
            history.append({"step": step, "eval_loss": eval_loss})
            run.log({"eval_loss": eval_loss}, step=step)
            print(f"step {step}: eval loss {eval_loss:.4f} (perplexity {math.exp(eval_loss):.2f})", flush=True)
    return history, total_steps


def main():
    args = parse_args()
    cfg = load_stage_config(args.config)
    rt = resolve_runtime(args.device)
    seed_everything(cfg["seed"])
    model, model_config = load_pretrained(args.init, args.model_config)
    model = model.to(rt.device)
    print(f"[model] {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M parameters from {args.init}")
    max_len = min(cfg["max_len"], model_config["context_length"])   # a tiny test model may have a short context
    train_set, valid_set = load_examples(cfg, args, get_tokenizer(), max_len)
    eval_before = evaluate(model, valid_set, cfg["batch_size"], rt)
    print(f"step 0: eval loss {eval_before:.4f} (pre-trained model, before SFT)", flush=True)

    with RunLogger(backend=cfg["logger"], project="gemma3-sft", config=cfg, log_path=cfg["log_path"]) as run:
        history, steps = train(model, train_set, valid_set, cfg, args, rt, run)

    save_lm(args.out, model, model_config, eval_loss=history[-1]["eval_loss"], eval_loss_before=eval_before,
            eval_history=history, steps=steps)
    print(f"[saved] {args.out} (eval loss {history[-1]['eval_loss']:.4f}, was {eval_before:.4f} before SFT)")


if __name__ == "__main__":
    main()
