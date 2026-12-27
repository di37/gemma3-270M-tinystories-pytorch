"""``Evaluator``: the same held-out prompts, seed and sampling settings for every checkpoint."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from alignment.cli import capped, load_stage
from alignment.data.instruct import EOS_ID, data_file, encode_prompt, format_prompt, get_tokenizer, load_records
from alignment.evaluation.metrics import COLUMNS, summarize
from alignment.models.checkpoints import frozen, load_lm, load_reward_model
from alignment.rl.rollout import pack, reward_scores
from alignment.rl.sampling import generate, kv_cache_enabled
from core.runtime import Runtime

CANDIDATES = ("sft", "ppo", "grpo")
RECORD_OVERSAMPLING = 4   # read this many records per wanted prompt, since some prompts are too long


class Evaluator:
    """Samples from each checkpoint, scores the stories and reports one table row per model.

    Attributes:
        args: Parsed arguments (checkpoint paths, ``valid_file``, ``out``, ``limit``).
        cfg: Evaluation config.
        runtime: Device and precision.
        enc: The GPT-2 tokenizer.
        reward_model: The frozen reward model.
        records: Held-out records with required words.
        prompts: Their prompt token ids.
    """

    def __init__(self, args: argparse.Namespace, cfg: dict, runtime: Runtime) -> None:
        """Loads the reward model and the held-out prompts.

        Args:
            args: Parsed arguments.
            cfg: Evaluation config.
            runtime: Device and precision.
        """
        self.args, self.cfg, self.runtime = args, cfg, runtime
        self.enc = get_tokenizer()
        self.reward_model = frozen(load_reward_model(args.reward_model)).to(runtime.device)
        self.records, self.prompts = self._load_prompts(self.reward_model.backbone.cfg["context_length"])

    @classmethod
    def from_args(cls, args: argparse.Namespace) -> Evaluator:
        """Loads the config and resolves the runtime (prints the ``[runtime]`` line).

        Args:
            args: Parsed command-line arguments.

        Returns:
            The evaluator.
        """
        cfg, runtime = load_stage(args)
        return cls(args, cfg, runtime)

    def _load_prompts(self, context_length: int) -> tuple[list[dict], list[list[int]]]:
        """Held-out records with required words whose prompt leaves room for ``max_new_tokens``."""
        path = data_file(self.args.valid_file or self.cfg["valid_file"], "valid")
        max_prompt = context_length - self.cfg["max_new_tokens"]
        wanted = capped(self.cfg["num_prompts"], self.args.limit)
        records = [r for r in load_records(path, require_words=True, limit=RECORD_OVERSAMPLING * wanted)
                   if len(encode_prompt(self.enc, r)) <= max_prompt][:wanted]
        print(f"[data] {len(records)} held-out prompts from {path}")
        return records, [encode_prompt(self.enc, r) for r in records]

    @torch.no_grad()
    def respond_and_score(self, model: torch.nn.Module) -> tuple[list[list[int]], list[float]]:
        """Responses (token lists) and their reward-model scores, in batches, from a fixed seed.

        Args:
            model: The policy to sample from.

        Returns:
            ``(responses, scores)``, one per prompt.
        """
        torch.manual_seed(self.cfg["seed"])
        ctx = self.runtime.autocast()
        responses, scores = [], []
        batch_size = self.cfg["batch_size"]
        for start in range(0, len(self.prompts), batch_size):
            chunk = self.prompts[start:start + batch_size]
            out = generate(model, chunk, self.cfg["max_new_tokens"], self.cfg["temperature"], self.cfg["top_k"],
                           ctx=ctx, use_cache=kv_cache_enabled(self.cfg), top_p=self.cfg.get("top_p"))
            batch = {k: v.to(self.runtime.device) for k, v in pack(chunk, out).items()}
            responses += out
            scores += reward_scores(self.reward_model, batch, ctx).tolist()
        return responses, scores

    def evaluate_model(self, path: str) -> tuple[dict, list[str]]:
        """Loads one checkpoint, samples, decodes and summarises.

        Args:
            path: An SFT / PPO / GRPO checkpoint.

        Returns:
            ``(summary row, decoded stories)``.
        """
        model, _, _ = load_lm(path, self.args.model_config)
        model = frozen(model).to(self.runtime.device)
        responses, scores = self.respond_and_score(model)
        ended = [r[-1:] == [EOS_ID] for r in responses]
        stories = [self.enc.decode(r[:-1] if e else r).strip() for r, e in zip(responses, ended, strict=True)]
        summary = summarize(stories, [r["words"] for r in self.records], ended, [len(r) for r in responses], scores)
        return summary, stories

    def run(self) -> dict:
        """Evaluates every checkpoint that exists, prints the table and samples, writes the JSON.

        Returns:
            The results as written to the output file.
        """
        results, stories = {}, {}
        for name in CANDIDATES:
            path = getattr(self.args, name)
            if not Path(path).exists():
                print(f"[skip] {name}: no checkpoint at {path}")
                continue
            results[name], stories[name] = self.evaluate_model(path)
            print(f"[done] {name}: " + ", ".join(f"{k} {v:.3f}" for k, v in results[name].items() if v is not None))
        print_table(results)
        print_samples(self.records, stories, self.cfg["num_samples_to_print"])
        return self.save(results, stories)

    def save(self, results: dict, stories: dict[str, list[str]]) -> dict:
        """Writes settings, metrics and the printed samples to ``--out`` (default: the config's ``out``).

        Args:
            results: Model name -> summary row from ``summarize``.
            stories: Model name -> decoded stories, one per held-out prompt.

        Returns:
            The JSON payload that was written: ``settings``, ``num_prompts``, ``models`` and ``samples``
            (the first ``num_samples_to_print`` prompts with every model's story).
        """
        n = self.cfg["num_samples_to_print"]
        payload = {"settings": self.cfg, "num_prompts": len(self.prompts), "models": results,
                   "samples": [{"prompt": format_prompt(r), **{k: v[i] for k, v in stories.items()}}
                               for i, r in enumerate(self.records[:n])]}
        out = Path(self.args.out or self.cfg["out"])
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(payload, indent=2))
        print(f"\n[saved] {out}")
        return payload


def print_table(results: dict[str, dict]) -> None:
    """Prints one row per model with the ``COLUMNS`` metrics (``n/a`` when undefined).

    Args:
        results: Model name -> summary row from ``summarize``.
    """
    print("\n" + f"{'model':<6}" + "".join(f"{c:>15}" for c in COLUMNS))
    for name, row in results.items():
        cells = "".join(f"{'n/a' if row[c] is None else format(row[c], '.3f'):>15}" for c in COLUMNS)
        print(f"{name:<6}" + cells)


def print_samples(records: list[dict], stories: dict[str, list[str]], n: int) -> None:
    """Prints the first ``n`` prompts with every model's story side by side.

    Args:
        records: Held-out records, in prompt order.
        stories: Model name -> decoded stories, aligned with ``records``.
        n: Number of samples to print (at most ``len(records)``).
    """
    for i in range(min(n, len(records))):
        print(f"\n===== sample {i + 1} =====\n{format_prompt(records[i])}")
        for name, texts in stories.items():
            print(f"--- {name}:\n{texts[i]}")
