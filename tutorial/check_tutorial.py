"""Runs the tutorial's commands the way a reader would, and stops at the first one that fails.

For each chapter (``tutorial/NN-*.md``, in file-name order) the checker takes every fenced ``bash`` block,
in order, and runs them in ONE bash session per chapter, from the repository root, with
``set -euo pipefail``. Variables a setup block defines carry over to the chapter's later blocks. Each
block has a time limit and its own log under ``runs/tutorial/check/<chapter>/``.

**Skipping a block.** Put this marker on the line directly above the opening fence, with a reason::

    <!-- skip-check: needs the DGX (150,000 micro-batches) -->
    ```bash
    python 02_pre_training.py
    ```

Use it for commands that need hardware a checker machine lacks or that run for hours. The marker is an
HTML comment, so readers of the rendered chapter do not see it.

**Size and device.** ``--size`` (default ``tiny``) is exported to every chapter shell as ``SIZE``, so a
chapter writes ``SIZE=${SIZE:-small}`` in its setup block: readers get ``small``, the checker overrides
it. ``--device`` is exported as ``DEVICE`` the same way (``DEVICE=${DEVICE:-auto}``).

Usage (from the repository root)::

    python tutorial/check_tutorial.py --list                    # the blocks, and which are skipped
    python tutorial/check_tutorial.py                           # every chapter, in this working copy
    python tutorial/check_tutorial.py --chapters 05 07          # a subset (file-name prefixes)
    python tutorial/check_tutorial.py --fresh                   # in a fresh copy with a fresh .venv
    python tutorial/check_tutorial.py --repeat --device cpu     # run the chain twice, compare the numbers
    python tutorial/check_tutorial.py --fresh --download        # also download and prepare the data

``--fresh`` copies the tracked and untracked-but-not-ignored files (``git ls-files -co
--exclude-standard``) to a new folder, creates ``.venv`` there with ``uv venv --python 3.12`` and
``uv pip install -r requirements-dev.txt`` (what Chapter 0 tells a reader to run), and symlinks the large
data (``data/processed_datasets/*.bin`` and ``data/instruct/``) from this copy when present. A real reader
downloads them instead (the data chapter and the first 04-08 run); the links only save the download.

``--fresh --download`` makes no links: the chapters download and prepare the data themselves, with an
empty Hugging Face cache inside the copy (``HF_HOME``), exactly as on a new machine.

``--repeat`` deletes ``runs/tutorial/<size>/`` before each of two passes and compares the numbers each
stage left (final losses, accuracies, rewards; ``tutorial/code/rebuild.py --metrics``). On the CPU they
must be identical; GPUs are not bit-for-bit repeatable.
"""

from __future__ import annotations

import argparse
import json
import os
import selectors
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_blocks import Block, discover_chapters, extract_blocks, select_chapters  # noqa: E402

__all__ = ["Block", "BlockResult", "ShellSession", "check_chapter", "discover_chapters", "extract_blocks",
           "main", "select_chapters"]
REPO = Path(__file__).resolve().parents[1]
SENTINEL = "__CHECK_TUTORIAL_BLOCK_DONE__"
DEFAULT_TIMEOUT = 3600.0
LARGE_DATA = ("data/processed_datasets/train.bin", "data/processed_datasets/validation.bin", "data/instruct")


@dataclass(frozen=True)
class BlockResult:
    """How one block went.

    Attributes:
        ok: The block finished with exit status 0 within the time limit.
        seconds: Wall time.
        log: The block's output file.
        detail: ``"ok"``, ``"exit status N"`` or ``"timed out after S s"``.
    """

    ok: bool
    seconds: float
    log: Path
    detail: str


class ShellSession:
    """One bash process that runs a chapter's blocks in turn, so variables and ``cd`` carry over.

    Each block is sourced with its output redirected to its log; a sentinel line on the shell's own
    output reports the exit status. With ``set -e`` a failing block ends the shell, which the session
    notices as the end of that output.

    Attributes:
        process: The bash process (its own process group, so a timeout can kill everything it started).
    """

    def __init__(self, cwd: Path, env: dict[str, str]) -> None:
        """Starts bash with ``set -euo pipefail``.

        Args:
            cwd: Working directory (the repository root).
            env: Environment of the shell.
        """
        self.process = subprocess.Popen(["bash", "--noprofile", "--norc"], cwd=cwd, env=env, stdin=subprocess.PIPE,
                                        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, start_new_session=True)
        self._buffer = b""
        self._send("set -euo pipefail\n")

    def _send(self, text: str) -> None:
        """Writes commands to the shell."""
        self.process.stdin.write(text.encode())
        self.process.stdin.flush()

    def _wait_for_sentinel(self, timeout: float) -> int | str:
        """The block's exit status, ``"exited"`` if the shell ended, or ``"timeout"``."""
        deadline = time.monotonic() + timeout
        with selectors.DefaultSelector() as selector:
            selector.register(self.process.stdout, selectors.EVENT_READ)
            while SENTINEL.encode() not in self._buffer or not self._buffer.endswith(b"\n"):
                remaining = deadline - time.monotonic()
                if remaining <= 0 or not selector.select(remaining):
                    return "timeout"
                chunk = os.read(self.process.stdout.fileno(), 4096)
                if not chunk:
                    return "exited"
                self._buffer += chunk
        status = int(self._buffer.split(SENTINEL.encode())[-1].split()[0])
        self._buffer = b""
        return status

    def run(self, script: Path, log: Path, timeout: float) -> BlockResult:
        """Runs one block (already written to ``script``) and waits for it.

        Args:
            script: The block's commands.
            log: Where its output goes.
            timeout: Seconds before the whole session is killed.

        Returns:
            The result.
        """
        start = time.monotonic()
        try:
            self._send(f"source {shlex.quote(str(script))} < /dev/null > {shlex.quote(str(log))} 2>&1\n"
                       f"echo {SENTINEL} $?\n")
            status = self._wait_for_sentinel(timeout)
        except BrokenPipeError:
            status = "exited"
        seconds = time.monotonic() - start
        if status == "timeout":
            self.close()
            return BlockResult(False, seconds, log, f"timed out after {timeout:g} s")
        if status == "exited":
            return BlockResult(False, seconds, log, f"exit status {self.process.wait()}")
        return BlockResult(status == 0, seconds, log, "ok" if status == 0 else f"exit status {status}")

    def close(self) -> None:
        """Ends the shell and everything it started."""
        if self.process.poll() is None:
            os.killpg(self.process.pid, signal.SIGKILL)
        self.process.wait()


def check_chapter(chapter: Path, root: Path, env: dict[str, str], log_dir: Path, timeout: float) -> bool:
    """Runs one chapter's blocks in one session and reports each; stops at the first failure.

    Args:
        chapter: The Markdown file.
        root: The repository root the commands run in.
        env: Environment of the shell.
        log_dir: Folder for this chapter's scripts and logs (emptied first).
        timeout: Seconds allowed per block.

    Returns:
        ``True`` if every block that runs succeeded.
    """
    shutil.rmtree(log_dir, ignore_errors=True)
    log_dir.mkdir(parents=True)
    blocks = extract_blocks(chapter.read_text())
    session = ShellSession(root, env)
    try:
        for block in blocks:
            where = f"{chapter.name}:{block.line} block {block.number}/{len(blocks)}"
            if block.skip_reason:
                print(f"[check] {where} skipped: {block.skip_reason}")
                continue
            script = log_dir / f"block_{block.number:02d}.sh"
            script.write_text(block.code)
            result = session.run(script, log_dir / f"block_{block.number:02d}.log", timeout)
            print(f"[check] {where} {result.detail} ({result.seconds:.1f} s)", flush=True)
            if not result.ok:
                print(f"----- the block -----\n{block.code}----- its output ({result.log}) -----\n"
                      f"{result.log.read_text(errors='replace') if result.log.exists() else ''}-----")
                return False
        return True
    finally:
        session.close()


def chapter_env(size: str, device: str | None, extra: dict[str, str] | None = None) -> dict[str, str]:
    """The environment of a chapter shell: this one, plus ``SIZE`` (and ``DEVICE``), without a venv.

    Args:
        size: Exported as ``SIZE``.
        device: Exported as ``DEVICE`` when given.
        extra: More variables to set.

    Returns:
        The environment.
    """
    env = {k: v for k, v in os.environ.items() if k not in ("VIRTUAL_ENV", "SIZE", "DEVICE")}
    env.update(SIZE=size, TUTORIAL_CHECK="1", **({"DEVICE": device} if device else {}), **(extra or {}))
    return env


def link_large_data(source: Path, target: Path) -> None:
    """Links the large data files that exist in ``source`` into ``target`` (saves the download).

    Args:
        source: This repository.
        target: The fresh copy.
    """
    for name in LARGE_DATA:
        if (source / name).exists() and not (target / name).exists():
            (target / name).parent.mkdir(parents=True, exist_ok=True)
            (target / name).symlink_to(source / name)


def download_env(root: Path) -> dict[str, str]:
    """Environment of a ``--download`` run: an empty Hugging Face cache inside the copy.

    Without it, files already in ``~/.cache/huggingface`` would be reused and the download never
    exercised, which is exactly what ``--download`` is there to test.

    Args:
        root: The fresh copy.

    Returns:
        The variables to add to every chapter's environment.
    """
    return {"HF_HOME": str(root / ".hf_home")}


def prepare_fresh(source: Path, target: Path, link_data: bool = True) -> Path:
    """A fresh working copy: the repository's files, a new ``.venv`` and, unless told not to, links to the
    large data.

    Args:
        source: This repository.
        target: An empty folder.
        link_data: Link the token files and the Instruct data instead of letting the chapters
            download and prepare them.

    Returns:
        ``target``.

    Raises:
        SystemExit: If ``uv`` is not installed or a setup command fails.
    """
    if shutil.which("uv") is None:
        raise SystemExit("[check] --fresh needs uv (https://docs.astral.sh/uv/)")
    listed = subprocess.run(["git", "ls-files", "-co", "--exclude-standard", "-z"], cwd=source, check=True,
                            capture_output=True).stdout.decode().split("\0")
    for name in filter(None, listed):
        if (source / name).is_file():
            (target / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source / name, target / name)
    env = chapter_env("tiny", None)
    for cmd in (["uv", "venv", "--python", "3.12"], ["uv", "pip", "install", "-r", "requirements-dev.txt"]):
        print("[check] " + shlex.join(cmd), flush=True)
        if subprocess.run(cmd, cwd=target, env=env, check=False).returncode != 0:
            raise SystemExit(f"[check] failed in {target}: {shlex.join(cmd)}")
    if link_data:
        link_large_data(source, target)
    return target


def chain_metrics(root: Path, size: str) -> dict:
    """The numbers the chain's stages left, read by ``tutorial/code/rebuild.py --metrics``.

    Args:
        root: The repository root (its ``.venv`` runs the script).
        size: The size preset.

    Returns:
        The metrics as a dict.
    """
    python = root / ".venv" / "bin" / "python"
    out = subprocess.run([str(python), "tutorial/code/rebuild.py", "--size", size, "--metrics"], cwd=root,
                         check=True, capture_output=True, text=True).stdout
    return json.loads(out)


def run_pass(chapters: list[Path], root: Path, args: argparse.Namespace, log_root: Path) -> bool:
    """Checks the chapters in order; stops at the first failing chapter.

    Args:
        chapters: The chapters to run.
        root: The repository root.
        args: Parsed command line (size, device, timeout).
        log_root: Folder for the per-chapter logs.

    Returns:
        ``True`` if every chapter passed.
    """
    env = chapter_env(args.size, args.device, download_env(root) if args.download else None)
    return all(check_chapter(c, root, env, log_root / c.stem, args.timeout) for c in chapters)


def list_blocks(chapters: list[Path]) -> None:
    """Prints every bash block with its line, whether it runs, and its first line.

    Args:
        chapters: The chapters to list.
    """
    for chapter in chapters:
        blocks = extract_blocks(chapter.read_text())
        runs = sum(b.skip_reason is None for b in blocks)
        print(f"{chapter.name}: {len(blocks)} bash blocks, {runs} run, {len(blocks) - runs} skipped")
        for b in blocks:
            state = "run " if b.skip_reason is None else f"skip ({b.skip_reason})"
            first = b.code.splitlines()[0][:70] if b.code.strip() else ""
            print(f"  line {b.line:4d}  block {b.number:2d}  {state:6s}  {first}")


def preset(name: str) -> str:
    """Checks a ``--size`` value: a folder of ``config/sizes/`` with a ``model_config.json``.

    Args:
        name: The preset name, e.g. ``tiny`` or your own ``medium``.

    Returns:
        The name, unchanged.

    Raises:
        argparse.ArgumentTypeError: If ``config/sizes/<name>/model_config.json`` does not exist.
    """
    if not (REPO / "config" / "sizes" / name / "model_config.json").exists():
        raise argparse.ArgumentTypeError(f"no size preset {name!r} in config/sizes/")
    return name


def build_parser() -> argparse.ArgumentParser:
    """The command line of the checker.

    Returns:
        The parser.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--chapters", nargs="+", metavar="PREFIX", help="file-name prefixes, e.g. 05 07-ppo")
    parser.add_argument("--tutorial_dir", type=Path, default=REPO / "tutorial", help="where the NN-*.md files are")
    parser.add_argument("--list", action="store_true", help="list the blocks and skip markers, run nothing")
    parser.add_argument("--size", default="tiny", type=preset, help="exported as SIZE")
    parser.add_argument("--device", choices=("auto", "cuda", "mps", "cpu"), help="exported as DEVICE")
    parser.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT, help="seconds per block")
    parser.add_argument("--fresh", action="store_true", help="run in a fresh copy with a fresh .venv")
    parser.add_argument("--fresh_dir", type=Path, help="where --fresh puts the copy (default: a new temp folder)")
    parser.add_argument("--repeat", action="store_true", help="run twice from scratch and compare the chain's numbers")
    parser.add_argument("--download", action="store_true",
                        help="with --fresh: no links to the data; the chapters download and prepare it, "
                             "with an empty Hugging Face cache, as on a new machine")
    return parser


def main(argv: list[str] | None = None) -> int:
    """Lists or runs the selected chapters.

    Args:
        argv: Command-line arguments (default: ``sys.argv[1:]``).

    Returns:
        The exit status: 0 if everything passed (or was listed), 1 otherwise.
    """
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.download and not args.fresh:
        parser.error("--download needs --fresh (it never touches this repository's data)")
    chapters = select_chapters(discover_chapters(args.tutorial_dir.resolve()), args.chapters)
    if args.list:
        list_blocks(chapters)
        return 0
    root = REPO
    if args.fresh:
        root = prepare_fresh(REPO, args.fresh_dir or Path(tempfile.mkdtemp(prefix="gemma3-tutorial-")),
                             link_data=not args.download)
        print(f"[check] fresh copy: {root} (delete it when you are done)")
    chapters = [root / c.relative_to(REPO) if c.is_relative_to(REPO) else c for c in chapters]
    results = []
    for attempt in range(2 if args.repeat else 1):
        if args.repeat:
            shutil.rmtree(root / "runs" / "tutorial" / args.size, ignore_errors=True)
            print(f"[check] pass {attempt + 1} of 2, from scratch", flush=True)
        if not run_pass(chapters, root, args, root / "runs" / "tutorial" / "check"):
            return 1
        results.append(chain_metrics(root, args.size) if args.repeat else None)
    if args.repeat:
        same = results[0] == results[1]
        print(f"[check] the two passes {'agree' if same else 'DIFFER'}:\n{json.dumps(results, indent=1)}")
        return 0 if same else 1
    print(f"[check] all {len(chapters)} chapters passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
