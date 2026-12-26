"""Stage 8: compare the SFT, PPO and GRPO models on held-out prompts.

Every model gets the same prompts (valid file, records that list required Words), the same seed and
the same sampling settings. Reported per model:
  rm_score       mean reward-model score (what PPO/GRPO optimise)
  word_coverage  fraction of the prompt's Words that appear in the story (checked directly, no RM)
  eos_rate       fraction of stories that end with <|endoftext|> within max_new_tokens
  mean_length    response length in tokens
  distinct_1/2   unique words / word pairs over all stories (low = repetitive)
If rm_score rises while the others fall, the policy is gaming the reward model (reward hacking).

Usage:  python 08_evaluate.py
        python 08_evaluate.py --limit 8 --device cpu      (quick smoke run)
"""
import json
from pathlib import Path

import torch

from alignment.checkpoints import frozen, load_lm, load_reward_model
from alignment.instruct import EOS_ID, data_file, encode_prompt, format_prompt, get_tokenizer, load_records
from alignment.metrics import summarize
from alignment.rollout import pack, reward_scores
from alignment.runtime import base_parser, capped, load_stage_config, resolve_runtime
from alignment.sampling import generate

COLUMNS = ("rm_score", "word_coverage", "eos_rate", "mean_length", "distinct_1", "distinct_2")


def parse_args():
    parser = base_parser("eval", __doc__.splitlines()[0], with_steps=False)
    parser.add_argument("--sft", default="data/models/sft_model.pt")
    parser.add_argument("--ppo", default="data/models/ppo_policy.pt")
    parser.add_argument("--grpo", default="data/models/grpo_policy.pt")
    parser.add_argument("--reward_model", default="data/models/reward_model.pt")
    parser.add_argument("--valid_file", default=None)
    parser.add_argument("--out", default=None, help="results JSON (default: the config's out)")
    return parser.parse_args()


def load_eval_prompts(args, cfg, enc, context_length):
    """Held-out records with required words whose prompt leaves room for max_new_tokens."""
    path = data_file(args.valid_file or cfg["valid_file"], "valid")
    max_prompt = context_length - cfg["max_new_tokens"]
    records = [r for r in load_records(path, require_words=True, limit=4 * capped(cfg["num_prompts"], args.limit))
               if len(encode_prompt(enc, r)) <= max_prompt][:capped(cfg["num_prompts"], args.limit)]
    print(f"[data] {len(records)} held-out prompts from {path}")
    return records, [encode_prompt(enc, r) for r in records]


@torch.no_grad()
def respond_and_score(model, reward_model, prompts, cfg, rt):
    """Responses (token lists) and their reward-model scores, in batches, from a fixed seed."""
    torch.manual_seed(cfg["seed"])
    responses, scores = [], []
    for start in range(0, len(prompts), cfg["batch_size"]):
        chunk = prompts[start:start + cfg["batch_size"]]
        out = generate(model, chunk, cfg["max_new_tokens"], cfg["temperature"], cfg["top_k"], ctx=rt.ctx)
        batch = {k: v.to(rt.device) for k, v in pack(chunk, out).items()}
        responses += out
        scores += reward_scores(reward_model, batch, rt.ctx).tolist()
    return responses, scores


def evaluate_model(path, records, prompts, reward_model, cfg, args, rt, enc):
    model, _, _ = load_lm(path, args.model_config)
    model = frozen(model).to(rt.device)
    responses, scores = respond_and_score(model, reward_model, prompts, cfg, rt)
    ended = [r[-1:] == [EOS_ID] for r in responses]
    stories = [enc.decode(r[:-1] if e else r).strip() for r, e in zip(responses, ended)]
    summary = summarize(stories, [r["words"] for r in records], ended, [len(r) for r in responses], scores)
    return summary, stories


def print_table(results):
    print("\n" + f"{'model':<6}" + "".join(f"{c:>15}" for c in COLUMNS))
    for name, row in results.items():
        cells = "".join(f"{'n/a' if row[c] is None else format(row[c], '.3f'):>15}" for c in COLUMNS)
        print(f"{name:<6}" + cells)


def print_samples(records, stories, n):
    for i in range(min(n, len(records))):
        print(f"\n===== sample {i + 1} =====\n{format_prompt(records[i])}")
        for name, texts in stories.items():
            print(f"--- {name}:\n{texts[i]}")


def main():
    args = parse_args()
    cfg = load_stage_config(args.config)
    rt = resolve_runtime(args.device)
    enc = get_tokenizer()
    reward_model = frozen(load_reward_model(args.reward_model)).to(rt.device)
    records, prompts = load_eval_prompts(args, cfg, enc, reward_model.backbone.cfg["context_length"])
    results, stories = {}, {}
    for name, path in (("sft", args.sft), ("ppo", args.ppo), ("grpo", args.grpo)):
        if not Path(path).exists():
            print(f"[skip] {name}: no checkpoint at {path}")
            continue
        results[name], stories[name] = evaluate_model(path, records, prompts, reward_model, cfg, args, rt, enc)
        print(f"[done] {name}: " + ", ".join(f"{k} {v:.3f}" for k, v in results[name].items() if v is not None))
    print_table(results)
    print_samples(records, stories, cfg["num_samples_to_print"])
    out = Path(args.out or cfg["out"])
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"settings": cfg, "num_prompts": len(prompts), "models": results,
                               "samples": [{"prompt": format_prompt(r), **{k: v[i] for k, v in stories.items()}}
                                           for i, r in enumerate(records[:cfg["num_samples_to_print"]])]}, indent=2))
    print(f"\n[saved] {out}")


if __name__ == "__main__":
    main()
