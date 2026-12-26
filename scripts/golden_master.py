"""Golden master: record every stage's numbers so a refactor can prove it changed nothing.

The script copies the repository's code into a scratch working directory, then runs each stage there
on the CPU in float32 with fixed seeds and a tiny model, and writes what it observed to one JSON file:

* ``model``     logits / hidden-state / loss hashes of a tiny Gemma3Model, generation ids, the parameter
                count of the full ``config/model_config.json`` (built on the meta device).
* ``data``      GPT-2 processor ids for a fixed string and seeded ``get_batch`` draws from the real
                ``data/processed_datasets/*.bin`` files.
* ``prep``      ``01_data_preparation.py`` on a synthetic TinyStories stand-in (hashes of both .bin files).
* ``pretrain``  ``02_pre_training.py`` on a tiny config: the full JSONL log, the learning rate after
                every optimizer update, the saved weights and training state; a re-run (already
                finished) and a crash-then-resume run.
* ``alignment`` scripts 04-08 end to end on a small Instruct fixture: logs, checkpoints, results
                and printed lines (timings removed).

Usage (from the repository root)::

    python scripts/golden_master.py --out /tmp/before.json
    python scripts/golden_master.py --out /tmp/after.json
    python scripts/golden_master.py --compare /tmp/before.json /tmp/after.json

Only the ``Api`` adapter in ``golden_probes.py`` knows how the code under test is called; everything else is the same
before and after a refactor.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import subprocess
import sys
from pathlib import Path

from golden_probes import PROBES, TINY_MODEL, load_digest, normalize_stdout, read_jsonl

REPO = Path(__file__).resolve().parents[1]
COPY_IGNORE = shutil.ignore_patterns(".git", ".venv", "__pycache__", ".pytest_cache", ".ruff_cache", "*.ipynb", "*.png")
ROOT_ONLY_IGNORE = {"data", "tutorial", "results"}   # top level only: alignment/data/ is code
PRETRAIN_MODEL = {**TINY_MODEL, "context_length": 64, "sliding_window": 16}
PRETRAIN_TRAINING = {
    "learning_rate": 1e-3, "max_iters": 30, "warmup_steps": 8, "min_lr": 1e-4, "eval_iters": 10,
    "batch_size": 2, "block_size": 32, "gradient_accumulation_steps": 4, "device": "cuda",
    "dtype": "bfloat16", "ptdtype": "float32", "logger": "local",
}


# ---------- pre-training (02) ----------

def _link_bins(data_dir, target):
    """Symlinks the real train/validation token files into ``target``."""
    target.mkdir(parents=True, exist_ok=True)
    for split in ("train", "validation"):
        os.symlink(data_dir / f"{split}.bin", target / f"{split}.bin")


def _pretrain_dir(work, name, data_dir):
    """A run directory with the tiny configs and the real token files."""
    run = work / name
    (run / "config").mkdir(parents=True)
    (run / "data" / "models").mkdir(parents=True)
    (run / "config" / "model_config.json").write_text(json.dumps(PRETRAIN_MODEL))
    (run / "config" / "training_config.json").write_text(json.dumps(PRETRAIN_TRAINING))
    _link_bins(data_dir, run / "data" / "processed_datasets")
    return run


def _pretrain_files(run):
    """The log and digests of the files a 02 run wrote."""
    models = run / "data" / "models"
    out = {"log": read_jsonl(models / "train_log.jsonl")}
    for name in ("best_model_params.pt", "training_state.pt"):
        out[name] = load_digest(models / name) if (models / name).exists() else None
    return out


def _run_probe(name, work, cwd, env_extra=None):
    """Runs one probe in a fresh process; returns (its result, its normalized stdout)."""
    env = {**os.environ, "PYTHONHASHSEED": "0", **(env_extra or {})}
    cmd = [sys.executable, str(Path(__file__).resolve()), "--probe", name, "--workdir", str(work)]
    res = subprocess.run(cmd, cwd=cwd, env=env, capture_output=True, text=True, timeout=1800)
    if res.returncode != 0:
        raise SystemExit(f"probe {name} failed:\n{res.stdout}\n{res.stderr}")
    marker = res.stdout.rindex("@@GM@@")
    return json.loads(res.stdout[marker + 6:]), normalize_stdout(res.stdout[:marker])


def record_pretrain(work, data_dir):
    """A straight run, a re-run of the finished run, and a crash-then-resume run of 02.

    Args:
        work: The scratch copy of the repository.
        data_dir: Directory with the real ``train.bin`` / ``validation.bin``.

    Returns:
        Probe results, normalized stdout and written files (log, best weights, training state)
        of each run, keyed ``straight``, ``rerun``, ``crash`` and ``resume``.
    """
    out = {}
    straight = _pretrain_dir(work, "pre_straight", data_dir)
    out["straight"], out["straight_stdout"] = _run_probe("pretrain", work, straight, {"GM_RUN": "pre_straight"})
    out["straight_files"] = _pretrain_files(straight)
    out["rerun"], out["rerun_stdout"] = _run_probe("pretrain", work, straight, {"GM_RUN": "pre_straight"})
    resumed = _pretrain_dir(work, "pre_resume", data_dir)
    out["crash"], out["crash_stdout"] = _run_probe("pretrain", work, resumed,
                                                   {"GM_RUN": "pre_resume", "GM_CRASH": "1"})
    out["crash_files"] = _pretrain_files(resumed)
    out["resume"], out["resume_stdout"] = _run_probe("pretrain", work, resumed, {"GM_RUN": "pre_resume"})
    out["resume_files"] = _pretrain_files(resumed)
    return out



# ---------- alignment scripts 04-08 ----------

NAMES = ["Tom", "Lily", "Ben", "Mia", "Sam"]
THINGS = ["ball", "kite", "cat", "boat", "cake", "tree"]


def _instruct_record(rng):
    """One synthetic Instruct record (text with its separator)."""
    name, a, b = rng.choice(NAMES), rng.choice(THINGS), rng.choice(THINGS)
    story = (f"{name} had a {a}. {name} liked the {a} very much.\n"
             f"One day {name} saw a {b}. \"Look!\" {name} said. They played all day. {name} was happy.")
    return (f"Features: Dialogue\nWords: {a}, {b}, happy\nSummary: {name} plays with a {a}.\n"
            f"Story: \n{story}\n<|endoftext|>\n")


def _write_instruct(path, n, seed):
    """Writes ``n`` synthetic Instruct records."""
    rng = random.Random(seed)
    path.write_text("".join(_instruct_record(rng) for _ in range(n)))


def _stage_config(work, tmp, name, **overrides):
    """A stage config with a local logger and test overrides."""
    cfg = json.loads((work / "config" / f"{name}_config.json").read_text())
    cfg.update(logger="local", log_path=str(tmp / f"{name}_log.jsonl"), **overrides)
    path = tmp / f"{name}_config.json"
    path.write_text(json.dumps(cfg))
    return path


def _script(work, script, *args):
    """Runs one numbered script on the CPU; returns its normalized stdout."""
    cmd = [sys.executable, script, "--device", "cpu", *map(str, args)]
    env = {**os.environ, "PYTHONHASHSEED": "0"}
    res = subprocess.run(cmd, cwd=work, env=env, capture_output=True, text=True, timeout=1800)
    if res.returncode != 0:
        raise SystemExit(f"{script} failed:\n{res.stdout}\n{res.stderr}")
    return normalize_stdout(res.stdout)


def _write_pretrained(work, path):
    """Saves seeded tiny weights as the stand-in for 02's output."""
    code = ("import json, sys, torch; from architecture.gemma3 import Gemma3Model; "
            "cfg = json.load(open(sys.argv[1])); torch.manual_seed(0); "
            "torch.save(Gemma3Model({**cfg, 'dtype': torch.float32}).state_dict(), sys.argv[2])")
    subprocess.run([sys.executable, "-c", code, str(path.parent / "model_config.json"), str(path)],
                   cwd=work, check=True)


def record_alignment(work):
    """Scripts 04-08 end to end on a small fixture.

    Args:
        work: The scratch copy of the repository (scripts run with it as the working directory).

    Returns:
        ``{"stdout", "logs", "checkpoints", "eval_results"}``: normalized printed lines per stage,
        JSONL logs without timings, checkpoint digests and the evaluation JSON.
    """
    tmp = work / "align"
    tmp.mkdir()
    train, valid, model_cfg = tmp / "train.txt", tmp / "valid.txt", tmp / "model_config.json"
    _write_instruct(train, 60, 0)
    _write_instruct(valid, 12, 1)
    model_cfg.write_text(json.dumps(TINY_MODEL))
    pre = tmp / "best_model_params.pt"
    _write_pretrained(work, pre)
    sft, rm, ppo, grpo = (tmp / n for n in ("sft_model.pt", "reward_model.pt", "ppo_policy.pt", "grpo_policy.pt"))
    data = ["--train_file", train, "--valid_file", valid]
    rl = dict(max_new_tokens=12, save_every=2, prompt_skip=0)
    out = {"stdout": {}}
    out["stdout"]["sft"] = _script(work, "04_sft.py", "--config",
                                   _stage_config(work, tmp, "sft", batch_size=4, eval_interval=2),
                                   "--model_config", model_cfg, "--init", pre, "--out", sft, *data,
                                   "--max_steps", 6, "--limit", 20)
    out["stdout"]["reward"] = _script(work, "05_reward_model.py", "--config",
                                      _stage_config(work, tmp, "reward", batch_size=2, eval_interval=3,
                                                    train_skip=0),
                                      "--sft", sft, "--out", rm, *data, "--max_steps", 6, "--limit", 20)
    out["stdout"]["ppo"] = _script(work, "06_ppo.py", "--config", _stage_config(work, tmp, "ppo", batch_size=2, **rl),
                                   "--sft", sft, "--reward_model", rm, "--out", ppo, "--train_file", train,
                                   "--max_steps", 3, "--limit", 6)
    out["stdout"]["grpo"] = _script(work, "07_grpo.py", "--config",
                                    _stage_config(work, tmp, "grpo", prompts_per_step=2, group_size=2, **rl),
                                    "--sft", sft, "--reward_model", rm, "--out", grpo, "--train_file", train,
                                    "--max_steps", 3, "--limit", 6)
    results = tmp / "eval_results.json"
    out["stdout"]["eval"] = _script(work, "08_evaluate.py", "--config",
                                    _stage_config(work, tmp, "eval", max_new_tokens=12, num_samples_to_print=2),
                                    "--sft", sft, "--ppo", ppo, "--grpo", grpo, "--reward_model", rm,
                                    "--valid_file", valid, "--limit", 2, "--out", results)
    out["logs"] = {n: read_jsonl(tmp / f"{n}_log.jsonl") for n in ("sft", "reward", "ppo", "grpo")}
    out["checkpoints"] = {p.name: load_digest(p) for p in (sft, rm, ppo, grpo)}
    out["eval_results"] = json.loads(results.read_text())
    return out


# --------------------------------------------------------------------------------------------------
# Driver
# --------------------------------------------------------------------------------------------------


def prepare_workdir(work, data_dir):
    """A fresh copy of the repository's code (no data, docs or git) with the token files linked.

    Args:
        work: Destination; deleted first if it exists.
        data_dir: Directory with the real ``train.bin`` / ``validation.bin``.

    Returns:
        Nothing; the copy is made in place at ``work``.
    """
    if work.exists():
        shutil.rmtree(work)

    def ignore(directory, names):
        """Skips caches everywhere and data/docs at the top level.

        Args:
            directory: The directory being copied.
            names: Entries of that directory.

        Returns:
            The entry names not to copy.
        """
        skipped = set(COPY_IGNORE(directory, names))
        return skipped | (ROOT_ONLY_IGNORE & set(names) if Path(directory).resolve() == REPO else set())

    shutil.copytree(REPO, work, ignore=ignore)
    (work / "data" / "models").mkdir(parents=True)
    _link_bins(data_dir, work / "data" / "processed_datasets")


def record(work, data_dir):
    """Runs every probe and stage.

    Args:
        work: Scratch directory for the copy of the repository.
        data_dir: Directory with the real ``train.bin`` / ``validation.bin``.

    Returns:
        The whole recording: ``model``, ``data``, ``prep``, ``pretrain`` and ``alignment``.
    """
    prepare_workdir(work, data_dir)
    result = {}
    for name in ("model", "data", "prep"):
        result[name], _ = _run_probe(name, work, work)
        print(f"[golden] {name} recorded", flush=True)
    result["pretrain"] = record_pretrain(work, data_dir)
    print("[golden] pretrain recorded", flush=True)
    result["alignment"] = record_alignment(work)
    print("[golden] alignment recorded", flush=True)
    return result


def compare(a, b, path="", diffs=None, counter=None):
    """Recursively lists every leaf where the two recordings differ.

    Args:
        a: The "before" recording (or a sub-tree of it).
        b: The "after" recording (or the matching sub-tree).
        path: Location of this sub-tree, for the messages.
        diffs: Accumulator of differences (created at the top level).
        counter: One-element list counting compared leaves (created at the top level).

    Returns:
        ``(differences, number_of_leaves_compared)``.
    """
    diffs = [] if diffs is None else diffs
    counter = counter if counter is not None else [0]
    if isinstance(a, dict) and isinstance(b, dict):
        for key in sorted(set(a) | set(b)):
            if key not in a or key not in b:
                diffs.append(f"{path}/{key}: only in {'after' if key not in a else 'before'}")
            else:
                compare(a[key], b[key], f"{path}/{key}", diffs, counter)
    elif isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        for i, (x, y) in enumerate(zip(a, b, strict=True)):
            compare(x, y, f"{path}[{i}]", diffs, counter)
    else:
        counter[0] += 1
        if a != b:
            diffs.append(f"{path}: {a!r} != {b!r}")
    return diffs, counter[0]


def main():
    """Records, compares, or (internally) runs one probe."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, help="where to write the recording (JSON)")
    parser.add_argument("--workdir", type=Path,
                        default=Path(os.environ.get("TMPDIR", "/tmp")) / "gemma3_golden_master")
    parser.add_argument("--data-dir", type=Path, default=REPO / "data" / "processed_datasets",
                        help="directory with the real train.bin / validation.bin")
    parser.add_argument("--compare", nargs=2, type=Path, metavar=("BEFORE", "AFTER"))
    parser.add_argument("--probe", choices=sorted(PROBES), help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.probe:
        sys.path.insert(0, str(args.workdir))
        result = PROBES[args.probe](args.workdir.resolve())
        print("@@GM@@" + json.dumps(result), flush=True)
    elif args.compare:
        before, after = (json.loads(p.read_text()) for p in args.compare)
        diffs, leaves = compare(before, after)
        print(f"compared {leaves} recorded values: {len(diffs)} differ")
        for line in diffs:
            print("  " + line)
        raise SystemExit(1 if diffs else 0)
    else:
        if args.out is None:
            parser.error("--out is required when recording")
        args.out.write_text(json.dumps(record(args.workdir.resolve(), args.data_dir.resolve()), indent=1))
        print(f"[golden] wrote {args.out}")


if __name__ == "__main__":
    main()
