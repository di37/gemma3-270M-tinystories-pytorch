"""Stage 6: RLHF with PPO.

Each step: sample responses to a batch of prompts from the policy, score them with the reward model,
subtract a KL penalty against the frozen SFT model, estimate advantages with GAE and the value head,
then take ppo_epochs clipped-PPO gradient steps on that batch.

Usage:  python 06_ppo.py
        python 06_ppo.py --max_steps 3 --limit 50 --device cpu      (quick smoke run)
"""
import time

import torch

from alignment.checkpoints import save_lm
from alignment.ppo import PolicyWithValue, masked_mean, ppo_update, prepare_advantages
from alignment.rl_setup import add_rl_args, eos_rate, load_prompts, load_rl_models, sampling_settings
from alignment.rollout import reward_scores, sample_batch, select_prompts, sequence_logprobs, token_logprobs
from alignment.runtime import base_parser, load_stage_config, resolve_runtime, seed_everything
from training.run_logger import RunLogger


@torch.no_grad()
def collect_rollout(policy, reference, reward_model, prompts, cfg, rt):
    """Sample, then record everything PPO needs from the models as they are *now* (old log-probs,
    old values, reference log-probs, reward-model scores)."""
    batch, responses, gen = sample_batch(policy.lm, prompts, sampling_settings(cfg), rt.device, rt.ctx)
    ids = batch["input_ids"]
    with rt.ctx:
        logits, values = policy(ids)
    rollout = {
        **batch,
        "old_logprobs": token_logprobs(logits, ids),
        "old_values": values[:, :-1].float(),       # value of the state before each action
        "ref_logprobs": sequence_logprobs(reference, ids, rt.ctx),
        "scores": reward_scores(reward_model, batch, rt.ctx),
    }
    return rollout, responses, gen


def step_metrics(rollout, responses, update, gen, seconds):
    mask = rollout["action_mask"]
    kl = ((rollout["old_logprobs"] - rollout["ref_logprobs"]) * mask).sum(dim=1).mean()   # per response
    return {"reward": float(rollout["scores"].mean()), "kl": float(kl), "eos_rate": eos_rate(responses),
            "mean_token_reward": float(masked_mean(rollout["rewards"], mask)), **update, **gen,
            "step_seconds": seconds}


def print_metrics(step, total, m):
    print(f"step {step}/{total} | reward {m['reward']:+.3f} | kl {m['kl']:.3f} | policy_loss {m['policy_loss']:+.4f} "
          f"| value_loss {m['value_loss']:.4f} | clipfrac {m['clipfrac']:.3f} | len {m['response_len']:.0f} "
          f"| eos {m['eos_rate']:.2f} | gen {m['gen_tokens_per_s']:.0f} tokens/s | {m['step_seconds']:.1f}s/step",
          flush=True)


def ppo_step(step, policy, reference, reward_model, optimizer, prompts, cfg, rt):
    start = time.perf_counter()
    batch_prompts = select_prompts(prompts, step - 1, cfg["batch_size"])
    rollout, responses, gen = collect_rollout(policy, reference, reward_model, batch_prompts, cfg, rt)
    rollout = prepare_advantages(rollout, cfg)
    update = ppo_update(policy, optimizer, rollout, cfg, rt.ctx)
    return step_metrics(rollout, responses, update, gen, time.perf_counter() - start)


def main():
    args = add_rl_args(base_parser("ppo", __doc__.splitlines()[0]), "data/models/ppo_policy.pt").parse_args()
    cfg = load_stage_config(args.config)
    rt = resolve_runtime(args.device)
    seed_everything(cfg["seed"])
    lm, reference, reward_model, model_config = load_rl_models(args, rt.device)
    policy = PolicyWithValue(lm).to(rt.device)
    prompts = load_prompts(args, cfg, model_config["context_length"])
    optimizer = torch.optim.AdamW([{"params": policy.lm.parameters(), "lr": cfg["learning_rate"]},
                                   {"params": policy.value_head.parameters(), "lr": cfg["value_lr"]}],
                                  betas=(0.9, 0.95), weight_decay=0.0)
    total = args.max_steps or cfg["max_steps"]

    with RunLogger(backend=cfg["logger"], project="gemma3-ppo", config=cfg, log_path=cfg["log_path"]) as run:
        for step in range(1, total + 1):
            metrics = ppo_step(step, policy, reference, reward_model, optimizer, prompts, cfg, rt)
            run.log(metrics, step=step)
            print_metrics(step, total, metrics)
            if step % cfg["save_every"] == 0 or step == total:
                save_lm(args.out, policy.lm, model_config, value_head=policy.value_head.state_dict(), step=step)
                print(f"[saved] {args.out} at step {step}", flush=True)


if __name__ == "__main__":
    main()
