"""Stage 7: RLHF with GRPO (Group Relative Policy Optimization).

Each step: take prompts_per_step prompts, sample group_size responses for each, score them with the
reward model, and push up the responses that beat their own group's average (no value head). A KL
term in the loss keeps the policy close to the frozen SFT model.

Usage:  python 07_grpo.py
        python 07_grpo.py --max_steps 3 --limit 50 --device cpu      (quick smoke run)
"""
import time

import torch

from alignment.checkpoints import save_lm
from alignment.grpo import group_advantages, grpo_update
from alignment.rl_setup import add_rl_args, eos_rate, load_prompts, load_rl_models, sampling_settings
from alignment.rollout import reward_scores, sample_batch, select_prompts, sequence_logprobs
from alignment.runtime import base_parser, load_stage_config, resolve_runtime, seed_everything
from training.run_logger import RunLogger


@torch.no_grad()
def collect_groups(model, reference, reward_model, prompts, cfg, rt):
    """group_size samples per prompt (consecutive rows), with old/reference log-probs and advantages."""
    repeated = [p for p in prompts for _ in range(cfg["group_size"])]
    batch, responses, gen = sample_batch(model, repeated, sampling_settings(cfg), rt.device, rt.ctx)
    scores = reward_scores(reward_model, batch, rt.ctx)
    rollout = {
        **batch,
        "old_logprobs": sequence_logprobs(model, batch["input_ids"], rt.ctx),
        "ref_logprobs": sequence_logprobs(reference, batch["input_ids"], rt.ctx),
        "scores": scores,
        "advantages": group_advantages(scores, cfg["group_size"]),
    }
    return rollout, responses, gen


def grpo_step(step, model, reference, reward_model, optimizer, prompts, cfg, rt):
    start = time.perf_counter()
    batch_prompts = select_prompts(prompts, step - 1, cfg["prompts_per_step"])
    rollout, responses, gen = collect_groups(model, reference, reward_model, batch_prompts, cfg, rt)
    update = grpo_update(model, optimizer, rollout, cfg, rt.ctx)
    group_std = rollout["scores"].view(-1, cfg["group_size"]).std(dim=1).mean() if cfg["group_size"] > 1 else 0.0
    return {"reward": float(rollout["scores"].mean()), "reward_std_in_group": float(group_std),
            "eos_rate": eos_rate(responses), **update, **gen, "step_seconds": time.perf_counter() - start}


def print_metrics(step, total, m):
    print(f"step {step}/{total} | reward {m['reward']:+.3f} | group std {m['reward_std_in_group']:.3f} "
          f"| loss {m['loss']:+.4f} | kl {m['kl']:.4f} | clipfrac {m['clipfrac']:.3f} | len {m['response_len']:.0f} "
          f"| eos {m['eos_rate']:.2f} | gen {m['gen_tokens_per_s']:.0f} tokens/s | {m['step_seconds']:.1f}s/step",
          flush=True)


def main():
    args = add_rl_args(base_parser("grpo", __doc__.splitlines()[0]), "data/models/grpo_policy.pt").parse_args()
    cfg = load_stage_config(args.config)
    rt = resolve_runtime(args.device)
    seed_everything(cfg["seed"])
    model, reference, reward_model, model_config = load_rl_models(args, rt.device)
    prompts = load_prompts(args, cfg, model_config["context_length"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["learning_rate"], betas=(0.9, 0.95), weight_decay=0.0)
    total = args.max_steps or cfg["max_steps"]

    with RunLogger(backend=cfg["logger"], project="gemma3-grpo", config=cfg, log_path=cfg["log_path"]) as run:
        for step in range(1, total + 1):
            metrics = grpo_step(step, model, reference, reward_model, optimizer, prompts, cfg, rt)
            run.log(metrics, step=step)
            print_metrics(step, total, metrics)
            if step % cfg["save_every"] == 0 or step == total:
                save_lm(args.out, model, model_config, step=step)
                print(f"[saved] {args.out} at step {step}", flush=True)


if __name__ == "__main__":
    main()
