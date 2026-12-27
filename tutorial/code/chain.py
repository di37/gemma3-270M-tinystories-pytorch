"""The tutorial's chain of stages: the command of each stage and the numbers it leaves behind.

Used by ``rebuild.py`` (which replays the commands) and by ``tutorial/check_tutorial.py --repeat``
(which compares ``metrics`` between two runs of the chain). The commands are exactly the ones the
chapters show, for one size preset::

    02_pre_training.py --training_config config/sizes/$SIZE/training_config.json
                       --model_config config/sizes/$SIZE/model_config.json
                       --out_dir runs/tutorial/$SIZE/pretrain
    04_sft.py          --config config/sizes/$SIZE/sft_config.json --model_config ...
                       --init runs/tutorial/$SIZE/pretrain/best_model_params.pt
                       --out runs/tutorial/$SIZE/sft/sft_model.pt
    05_reward_model.py --config .../reward_config.json --model_config ... --sft .../sft/sft_model.pt
                       --out runs/tutorial/$SIZE/reward_model/reward_model.pt
    06_ppo.py          --config .../ppo_config.json --model_config ... --sft ... --reward_model ...
                       --out runs/tutorial/$SIZE/ppo/ppo_policy.pt
    07_grpo.py         (the same with grpo)
    08_evaluate.py     --config .../eval_config.json --model_config ... --sft ... --ppo ... --grpo ...
                       --reward_model ...       (results: the config's out, runs/tutorial/$SIZE/eval/)
"""

from __future__ import annotations

import json
from pathlib import Path

import torch
from tutorial_lib import STAGE_CONFIGS, STAGES, config_file, stage_dir, stage_output

SCRIPTS = {"pretrain": "02_pre_training.py", "sft": "04_sft.py", "reward_model": "05_reward_model.py",
           "ppo": "06_ppo.py", "grpo": "07_grpo.py", "eval": "08_evaluate.py"}


def stage_args(size: str, stage: str) -> list[str]:
    """The script and flags of one stage (without the Python interpreter).

    Args:
        size: The size preset.
        stage: One of ``STAGES``.

    Returns:
        E.g. ``["04_sft.py", "--config", "config/sizes/small/sft_config.json", ...]``.
    """
    common = ["--model_config", config_file(size, "model_config")]
    out = stage_output(size, stage)
    rl = ["--sft", stage_output(size, "sft"), "--reward_model", stage_output(size, "reward_model"), "--out", out]
    flags = {
        "pretrain": ["--training_config", config_file(size, "training_config"), *common,
                     "--out_dir", str(stage_dir(size, "pretrain"))],
        "sft": ["--init", stage_output(size, "pretrain"), "--out", out],
        "reward_model": ["--sft", stage_output(size, "sft"), "--out", out],
        "ppo": rl,
        "grpo": rl,
        "eval": ["--sft", stage_output(size, "sft"), "--ppo", stage_output(size, "ppo"),
                 "--grpo", stage_output(size, "grpo"), "--reward_model", stage_output(size, "reward_model")],
    }[stage]
    if stage != "pretrain":
        flags = ["--config", config_file(size, STAGE_CONFIGS[stage]), *common, *flags]
    return [SCRIPTS[stage], *flags]


def stages_upto(last: str) -> list[str]:
    """The stages that must run, in order, to produce ``last``'s output.

    PPO and GRPO are independent, so GRPO does not need PPO; evaluation needs both.

    Args:
        last: One of ``STAGES``.

    Returns:
        The stages, in chain order.
    """
    wanted = STAGES[:STAGES.index(last) + 1]
    return [s for s in wanted if not (last == "grpo" and s == "ppo")]


def _last_log_record(path: Path, key: str) -> dict | None:
    """The last line of a JSONL log that has ``key``."""
    if not path.exists():
        return None
    records = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    matching = [r for r in records if key in r]
    return matching[-1] if matching else None


def _log_path(size: str, stage: str) -> Path:
    """The log file a stage's config names."""
    return Path(json.loads(Path(config_file(size, STAGE_CONFIGS[stage])).read_text())["log_path"])


def metrics(size: str) -> dict:
    """The headline numbers of every stage that has run: enough to tell two runs of the chain apart.

    Args:
        size: The size preset.

    Returns:
        ``{"pretrain": {...}, "sft": {...}, ...}`` for the stages whose output exists.
    """
    found: dict = {}
    state_file = stage_dir(size, "pretrain") / "training_state.pt"
    if state_file.exists():
        state = torch.load(state_file, map_location="cpu", weights_only=False)
        found["pretrain"] = {"val_loss": state["validation_loss_list"][-1], "best_val_loss": state["best_val_loss"]}
    for stage, keys in (("sft", ("eval_loss", "eval_loss_before")), ("reward_model", ("accuracy", "accuracy_before"))):
        if Path(stage_output(size, stage)).exists():
            ckpt = torch.load(stage_output(size, stage), map_location="cpu", weights_only=True)
            found[stage] = {k: ckpt[k] for k in keys}
    for stage in ("ppo", "grpo"):
        ran = Path(stage_output(size, stage)).exists()
        record = _last_log_record(_log_path(size, stage), "reward") if ran else None
        if record is not None:
            found[stage] = {"step": record["step"], "reward": record["reward"], "kl": record.get("kl")}
    if Path(stage_output(size, "eval")).exists():
        results = json.loads(Path(stage_output(size, "eval")).read_text())["models"]
        found["eval"] = {name: row["rm_score"] for name, row in results.items()}
    return found
