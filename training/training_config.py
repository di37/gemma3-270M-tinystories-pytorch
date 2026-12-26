import os, sys
from os.path import dirname as up

sys.path.append(os.path.abspath(os.path.join(up(__file__), os.pardir)))

# Training Config
import torch
from contextlib import nullcontext
from torch.optim.lr_scheduler import LinearLR,SequentialLR, CosineAnnealingLR

import json

TRAINING_CONFIG_PATH = 'config/training_config.json'

with open(TRAINING_CONFIG_PATH, 'r') as f:
    training_config = json.load(f)

learning_rate = training_config["learning_rate"] #more stable training, earlier 1e-4
max_iters = training_config["max_iters"] #increase from 25000
warmup_steps = training_config["warmup_steps"] #smoother initial train, earlier 100
min_lr = training_config["min_lr"] #lower rate, earlier 5e-4
eval_iters = training_config["eval_iters"] # increased from 100
batch_size = training_config["batch_size"] # changed from 16, better gradient estimate
block_size = training_config["block_size"] #changed from 64, capture longer range dependencies

gradient_accumulation_steps = training_config["gradient_accumulation_steps"] # reduced from 50

def resolve_device_and_dtype(config_device, config_dtype, cuda, cuda_bf16, mps):
    """(device, autocast dtype). FIX: adds Apple-silicon GPUs (mps), which support bfloat16;
    the CPU runs plain float32 (no autocast)."""
    if cuda:
        return config_device, (config_dtype if cuda_bf16 else 'float16')  # float16 uses a GradScaler
    if mps:
        return 'mps', 'bfloat16'
    return 'cpu', 'float32'


device, dtype = resolve_device_and_dtype(
    training_config["device"], training_config["dtype"],
    cuda=torch.cuda.is_available(),
    cuda_bf16=torch.cuda.is_available() and torch.cuda.is_bf16_supported(),
    mps=torch.backends.mps.is_available(),
)
device_type = 'cuda' if 'cuda' in device else device # for later use in torch.autocast
# note: float16 data type will automatically use a GradScaler

ptdtype = {'float32': torch.float32, 'bfloat16': torch.bfloat16, 'float16': torch.float16}[dtype]
ctx = nullcontext() if device == 'cpu' else torch.amp.autocast(device_type=device_type, dtype=ptdtype)

# FIX: parameters (master weights) stay in float32 ("ptdtype" in training_config.json); autocast
# runs the matmuls in bfloat16. Weights stored in bf16 lose most AdamW updates to rounding.
param_dtype = {'float32': torch.float32, 'bfloat16': torch.bfloat16}[training_config.get("ptdtype", "float32")]
logger_backend = training_config.get("logger", "auto")  # "auto" | "wandb" | "local"