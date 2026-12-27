"""Golden-master probes: what each recording runs inside the scratch copy of the repository.

Every probe runs in its own process (``golden_master.py --probe NAME``) with the working copy first on
``sys.path``, and returns a JSON-able dict. Only the ``Api`` adapter knows how the code under test is
called; everything else stays the same before and after a refactor.
"""

from __future__ import annotations

import functools
import hashlib
import json
import os
import random
import re
import runpy
import sys
from pathlib import Path

TIMING_KEYS = {"gen_seconds", "gen_tokens_per_s", "step_seconds"}
CRASH_AFTER_UPDATES = 7   # 02 crash run: stop at the 7th optimizer update (micro-batch 27)

TINY_MODEL = {
    "vocab_size": 50257, "context_length": 256, "emb_dim": 64, "n_heads": 4, "n_layers": 2,
    "hidden_dim": 128, "head_dim": 16, "qk_norm": True, "n_kv_groups": 1, "rope_local_base": 10000.0,
    "rope_base": 1000000.0, "sliding_window": 32, "layer_types": ["sliding_attention", "full_attention"],
    "dtype": "bfloat16", "query_pre_attn_scalar": 16,
}
PRETRAIN_MODEL = {**TINY_MODEL, "context_length": 64, "sliding_window": 16}
PRETRAIN_TRAINING = {
    "learning_rate": 1e-3, "max_iters": 30, "warmup_steps": 8, "min_lr": 1e-4, "eval_iters": 10,
    "batch_size": 2, "block_size": 32, "gradient_accumulation_steps": 4, "device": "cuda",
    "dtype": "bfloat16", "ptdtype": "float32", "logger": "local",
}


# --------------------------------------------------------------------------------------------------
# The only part that changes with the code under test.
# --------------------------------------------------------------------------------------------------

class Api:
    """How the golden master reaches into the code under test."""

    @staticmethod
    def build_model(cfg):
        """A ``Gemma3Model`` from a config dict.

        Args:
            cfg: Model config whose ``dtype`` is a ``torch.dtype``.

        Returns:
            The freshly initialised model.
        """
        from architecture.gemma3 import Gemma3Model
        return Gemma3Model(cfg)

    @staticmethod
    def hidden_states(model, input_ids):
        """Final-norm hidden states of the model.

        Args:
            model: A ``Gemma3Model``.
            input_ids: ``(B, T)`` token ids.

        Returns:
            ``(B, T, emb_dim)`` hidden states.
        """
        return model.hidden_states(input_ids)

    @staticmethod
    def full_model_config():
        """The shipped model shape.

        Returns:
            ``config/model_config.json`` as a dict (``dtype`` still a name).
        """
        from architecture import load_model_config
        return load_model_config()

    @staticmethod
    def sample(model, prompts, max_new_tokens, temperature, top_k):
        """The alignment stages' batched sampler.

        Args:
            model: The language model.
            prompts: Prompt token-id lists.
            max_new_tokens: Upper bound on each response's length.
            temperature: Softmax temperature.
            top_k: Top-k filter.

        Returns:
            The new token ids of each row.
        """
        from alignment.rl.sampling import generate
        return generate(model, prompts, max_new_tokens, temperature, top_k)

    @staticmethod
    def gpt2_ids(text):
        """The pre-training tokenizer's output for one story.

        Args:
            text: The story.

        Returns:
            ``{"ids": [...], "len": n}``.
        """
        from data_processor import processor_gpt2_tokenizer
        return processor_gpt2_tokenizer({"text": text})

    @staticmethod
    def get_batch(split, block_size, batch_size):
        """One random batch from ``data/processed_datasets`` on the CPU.

        Args:
            split: ``"train"`` or ``"val"``.
            block_size: Tokens per window.
            batch_size: Windows per batch.

        Returns:
            ``(x, y)``, two ``(batch_size, block_size)`` int64 tensors.
        """
        from training import MemmapBatcher
        return MemmapBatcher(block_size, batch_size, "cpu", "cpu").get_batch(split)


# --------------------------------------------------------------------------------------------------
# Digests
# --------------------------------------------------------------------------------------------------

def tensor_digest(t):
    """SHA-256 of a tensor's bytes, with its dtype and shape.

    Args:
        t: Any tensor (bfloat16 is hashed through a uint8 view).

    Returns:
        ``{"sha256", "dtype", "shape"}``.
    """
    import torch
    t = t.detach().cpu().contiguous()
    raw = t.view(torch.uint8) if t.dtype == torch.bfloat16 else t
    return {"sha256": hashlib.sha256(raw.numpy().tobytes()).hexdigest(), "dtype": str(t.dtype),
            "shape": list(t.shape)}


def digest(obj):
    """A JSON-able fingerprint of nested checkpoints: tensors by hash, everything else by value.

    Args:
        obj: A tensor, dict, list/tuple, number, string, ``None`` or other object.

    Returns:
        The same structure with tensors replaced by ``tensor_digest``, floats by ``repr`` and other
        objects by ``repr``.
    """
    import torch
    if isinstance(obj, torch.Tensor):
        return tensor_digest(obj)
    if isinstance(obj, dict):
        return {str(k): digest(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [digest(v) for v in obj]
    if isinstance(obj, float):
        return repr(obj)
    if obj is None or isinstance(obj, (bool, int, str)):
        return obj
    return repr(obj)


def load_digest(path):
    """``digest`` of a ``torch.save`` file.

    Args:
        path: The checkpoint.

    Returns:
        The digest of its contents.
    """
    import torch
    return digest(torch.load(path, map_location="cpu", weights_only=False))


def read_jsonl(path):
    """A JSONL log without its wall-clock entries.

    Args:
        path: The log file.

    Returns:
        One dict per line, without ``TIMING_KEYS``.
    """
    rows = [json.loads(line) for line in Path(path).read_text().splitlines()]
    return [{k: v for k, v in row.items() if k not in TIMING_KEYS} for row in rows]


def normalize_stdout(text):
    """Printed lines without wall-clock numbers.

    Args:
        text: Captured stdout.

    Returns:
        The lines, with tokens/s and s/step values replaced by ``#``.
    """
    lines = []
    for line in text.splitlines():
        line = re.sub(r"[\d,.]+(?= tokens/s)", "#", line)
        line = re.sub(r"[\d.]+s/step", "#s/step", line)
        lines.append(line)
    return lines


# --------------------------------------------------------------------------------------------------
# Probes (each runs in its own process, cwd and sys.path set to the working copy)
# --------------------------------------------------------------------------------------------------

def probe_model(_work):
    """Tiny-model logits, hidden states, loss, generations; parameter count of the full config.

    Args:
        _work: The working copy (unused; the probe runs inside it).

    Returns:
        Hashes and sums of logits / hidden states, the loss, state-dict keys, the full config's
        parameter count, ``generate`` outputs and the batched sampler's output.
    """
    import torch
    cfg = {**TINY_MODEL, "dtype": torch.float32}
    torch.manual_seed(0)
    model = Api.build_model(cfg).eval()
    x = torch.randint(0, 50257, (2, 40), generator=torch.Generator().manual_seed(1))
    with torch.no_grad():
        logits, loss = model(x, x)
        hidden = Api.hidden_states(model, x)
    with torch.device("meta"):
        full = Api.build_model({**Api.full_model_config(), "dtype": torch.float32})
    prompt = torch.tensor([[11, 12, 13, 14]])
    torch.manual_seed(5)
    default_gen = model.generate(prompt, 8)
    torch.manual_seed(6)
    topk_gen = model.generate(prompt, 8, temperature=0.7, top_k=5)
    torch.manual_seed(3)
    sampled = Api.sample(model, [[1, 2, 3], [4, 5]], 6, 1.0, 10)
    return {
        "logits": tensor_digest(logits), "loss": repr(float(loss)), "hidden": tensor_digest(hidden),
        "logits_sum": repr(float(logits.double().sum())), "hidden_sum": repr(float(hidden.double().sum())),
        "state_dict_keys": list(model.state_dict()),
        "full_param_count": sum(p.numel() for p in full.parameters()),
        "generate_default": default_gen.tolist(), "generate_topk": topk_gen.tolist(),
        "sampler": sampled,
    }


def probe_data(_work):
    """Tokenizer ids for a fixed string and seeded batches from the real .bin files.

    Args:
        _work: The working copy (unused; the probe runs inside it).

    Returns:
        ``{"gpt2": ..., "batches": {"train": ..., "val": ...}}``.
    """
    import torch
    out = Api.gpt2_ids("Once upon a time, Tom met a café owner.\nThe end!")
    batches = {}
    for split, seed in (("train", 11), ("val", 12)):
        torch.manual_seed(seed)
        x, y = Api.get_batch(split, 64, 4)
        batches[split] = {"x": tensor_digest(x), "y": tensor_digest(y), "x_head": x[:, :8].tolist()}
    return {"gpt2": out, "batches": batches}


def synthetic_stories(n, seed):
    """``n`` short, deterministic stand-in stories (with some non-ASCII text).

    Args:
        n: Number of stories.
        seed: Seed of the private RNG.

    Returns:
        The stories.
    """
    rng = random.Random(seed)
    names, things = ["Tom", "Lily", "Ben", "Mia", "Zoë"], ["ball", "kite", "cat", "boat", "café"]
    return [f"{rng.choice(names)} had a {rng.choice(things)} number {i}. It was {'very ' * (i % 4)}fun!"
            for i in range(n)]


def probe_prep(work):
    """``01_data_preparation.py`` on synthetic splits (``datasets.load_dataset`` is replaced).

    Args:
        work: The working copy; the run happens in ``work/prep``.

    Returns:
        SHA-256 and size of the written ``train.bin`` and ``validation.bin``.
    """
    import datasets
    prep = work / "prep"
    (prep / "data" / "processed_datasets").mkdir(parents=True)
    fake = datasets.DatasetDict({
        "train": datasets.Dataset.from_dict({"text": synthetic_stories(1500, 0)}),
        "validation": datasets.Dataset.from_dict({"text": synthetic_stories(1100, 1)}),
    })
    datasets.load_dataset = lambda *a, **k: fake
    os.chdir(prep)
    runpy.run_path(str(work / "01_data_preparation.py"), run_name="__main__")
    out = {}
    for split in ("train", "validation"):
        raw = (prep / "data" / "processed_datasets" / f"{split}.bin").read_bytes()
        out[split] = {"sha256": hashlib.sha256(raw).hexdigest(), "bytes": len(raw)}
    return out

def probe_pretrain(work):
    """One invocation of 02 in ``work/<GM_RUN>``; ``GM_CRASH=1`` stops it at the 7th update.

    Args:
        work: The working copy.

    Returns:
        ``{"lrs": learning rate after every scheduler step, "crashed": bool}``.
    """
    import torch
    from torch.optim.lr_scheduler import SequentialLR
    real_is_available = torch.backends.mps.is_available

    @functools.wraps(real_is_available)
    def no_mps():
        """CPU only, so every number is exact float32.

        Returns:
            ``False``.
        """
        return False

    torch.backends.mps.is_available = no_mps
    lrs, crash = [], os.environ.get("GM_CRASH") == "1"
    original = SequentialLR.step

    def recording_step(self, *args, **kwargs):
        """Records the learning rate after every scheduler step (and crashes on request).

        Args:
            self: The ``SequentialLR`` being stepped.
            *args: Passed on to the real ``step``.
            **kwargs: Passed on to the real ``step``.
        """
        original(self, *args, **kwargs)
        lrs.append(repr(self.optimizer.param_groups[0]["lr"]))
        if crash and len(lrs) == CRASH_AFTER_UPDATES:
            raise RuntimeError("golden-master crash")

    SequentialLR.step = recording_step
    run = work / os.environ["GM_RUN"]
    os.chdir(run)
    crashed = False
    sys.argv = [str(work / "02_pre_training.py")]     # the script parses its own (optional) flags
    try:
        runpy.run_path(str(work / "02_pre_training.py"), run_name="__main__")
    except RuntimeError as err:
        crashed = str(err) == "golden-master crash"
        if not crashed:
            raise
    return {"lrs": lrs, "crashed": crashed}



PROBES = {"model": probe_model, "data": probe_data, "prep": probe_prep, "pretrain": probe_pretrain}
