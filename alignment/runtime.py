import os, sys
from os.path import dirname as up

sys.path.append(os.path.abspath(os.path.join(up(__file__), os.pardir)))

# Device, precision and command-line plumbing shared by scripts 04-08.
#
# Same policy as pre-training (training/training_config.py): CUDA, then Apple GPU (mps), then CPU;
# weights stay float32 (the "master weights") and GPU forward passes run under bf16 autocast.

import argparse
import json
import random
from contextlib import nullcontext
from dataclasses import dataclass

import torch

from training.training_config import resolve_device_and_dtype

DEVICE_CHOICES = ("auto", "cuda", "mps", "cpu")


@dataclass(frozen=True)
class Runtime:
    device: str
    dtype: str          # autocast dtype name: "bfloat16" on GPUs, "float32" (no autocast) on the CPU
    ctx: object         # the autocast context to wrap forward passes in


def _available(requested):
    cuda, mps = torch.cuda.is_available(), torch.backends.mps.is_available()
    if requested == "cuda" and not cuda:
        raise SystemExit("--device cuda requested but torch.cuda.is_available() is False")
    if requested == "mps" and not mps:
        raise SystemExit("--device mps requested but torch.backends.mps.is_available() is False")
    use = {"auto": (cuda, mps), "cuda": (True, False), "mps": (False, True), "cpu": (False, False)}
    return use[requested]


def resolve_runtime(requested="auto"):
    """Pick the device and autocast dtype, print the [runtime] line, and return a Runtime."""
    cuda, mps = _available(requested)
    device, dtype = resolve_device_and_dtype("cuda", "bfloat16", cuda=cuda,
                                             cuda_bf16=cuda and torch.cuda.is_bf16_supported(), mps=mps)
    if dtype == "float16":   # old GPUs without bf16: fp16 would need a GradScaler, so stay in float32
        dtype = "float32"
    ctx = nullcontext() if dtype == "float32" else torch.autocast(device_type=device.split(":")[0],
                                                                  dtype=torch.bfloat16)
    print(f"[runtime] device={device} dtype={dtype} (weights float32)", flush=True)
    return Runtime(device=device, dtype=dtype, ctx=ctx)


def seed_everything(seed):
    random.seed(seed)
    torch.manual_seed(seed)


def load_stage_config(path):
    """A stage's JSON config without its documentation keys (those starting with '_')."""
    with open(path) as f:
        return {k: v for k, v in json.load(f).items() if not k.startswith("_")}


def base_parser(stage, description, with_steps=True):
    """Arguments every alignment script shares (evaluation has no training steps to cap)."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--config", default=f"config/{stage}_config.json", help="stage hyper-parameters (JSON)")
    parser.add_argument("--model_config", default="config/model_config.json",
                        help="model shape; used when a checkpoint does not carry its own")
    parser.add_argument("--device", choices=DEVICE_CHOICES, default="auto")
    if with_steps:
        parser.add_argument("--max_steps", type=int, default=None, help="stop after this many steps (smoke runs)")
    parser.add_argument("--limit", type=int, default=None, help="use at most this many examples/prompts")
    return parser


def capped(value, limit):
    return value if limit is None else min(value, limit)
