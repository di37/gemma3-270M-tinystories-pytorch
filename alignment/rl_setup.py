import os, sys
from os.path import dirname as up

sys.path.append(os.path.abspath(os.path.join(up(__file__), os.pardir)))

# Setup shared by the two RL scripts (06_ppo.py, 07_grpo.py): arguments, prompt pool, and the three
# models every RLHF run needs - the policy being trained, a frozen copy of the SFT model as the
# reference for the KL term, and the frozen reward model.

import copy

from alignment.checkpoints import frozen, load_lm, load_reward_model
from alignment.instruct import EOS_ID, data_file, encode_prompt, get_tokenizer, load_records
from alignment.runtime import capped


def add_rl_args(parser, default_out):
    parser.add_argument("--sft", default="data/models/sft_model.pt", help="initial policy and reference model")
    parser.add_argument("--reward_model", default="data/models/reward_model.pt")
    parser.add_argument("--out", default=default_out)
    parser.add_argument("--train_file", default=None, help="prompt source (default: the config's train_file)")
    return parser


def load_prompts(args, cfg, context_length):
    """Prompt token lists from the train file, after the slices SFT and the reward model used.
    Prompts too long to leave room for max_new_tokens in the context are skipped."""
    path = data_file(args.train_file or cfg["train_file"], "train")
    records = load_records(path, limit=capped(cfg["num_prompts"], args.limit), skip=cfg["prompt_skip"])
    max_prompt = context_length - cfg["max_new_tokens"]
    enc = get_tokenizer()
    prompts = [p for p in (encode_prompt(enc, r) for r in records) if len(p) <= max_prompt]
    if not prompts:
        raise SystemExit(f"no prompt fits: context_length {context_length} - max_new_tokens {cfg['max_new_tokens']}")
    print(f"[data] {len(prompts)} prompts from {path} (skip {cfg['prompt_skip']})")
    return prompts


def load_rl_models(args, device):
    """(policy LM, frozen reference LM, frozen reward model, model_config), all on `device`.
    The policy and the reference both start as the SFT model."""
    lm, model_config, _ = load_lm(args.sft, args.model_config, what="SFT model")
    reference = frozen(copy.deepcopy(lm)).to(device)
    reward_model = frozen(load_reward_model(args.reward_model)).to(device)
    return lm.to(device), reference, reward_model, model_config


def sampling_settings(cfg):
    return {k: cfg[k] for k in ("max_new_tokens", "temperature", "top_k")}


def eos_rate(responses):
    return sum(r[-1:] == [EOS_ID] for r in responses) / len(responses)
