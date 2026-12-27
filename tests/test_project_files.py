"""requirements*.txt cover every third-party import, and CI lints and tests on CPU PyTorch."""
import ast
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FIRST_PARTY = {"alignment", "analysis", "architecture", "block", "config", "core", "data_processor", "training",
               "scripts", "tests", "alignment_fixtures", "analysis_fixtures", "golden_probes"}


def _requirement_names(path):
    """Package names listed in a requirements file, following ``-r`` includes."""
    names = set()
    for line in path.read_text().splitlines():
        line = line.split("#")[0].strip()
        if line.startswith("-r "):
            names |= _requirement_names(path.parent / line[3:].strip())
        elif line:
            names.add(re.split(r"[<>=!~\[ ]", line)[0].lower().replace("-", "_"))
    return names


NOT_SOURCE_ANYWHERE = {".venv", ".git", ".claude", "__pycache__", "node_modules"}
NOT_SOURCE_PREFIXES = (("runs",), ("data",), ("book", "build"))   # git-ignored at these paths only


def _python_files():
    """The project's Python files, relative to the root.

    In a git checkout: tracked and new files that ``.gitignore`` does not exclude. Without git (a
    downloaded ZIP, or the tutorial checker's fresh copy): every ``.py`` file outside the folders that
    ``.gitignore`` excludes.
    """
    try:
        out = subprocess.run(["git", "ls-files", "-co", "--exclude-standard", "*.py"], cwd=ROOT, text=True,
                             capture_output=True, check=True).stdout
        return out.split()
    except (OSError, subprocess.CalledProcessError):
        return sorted(str(path.relative_to(ROOT)) for path in ROOT.rglob("*.py") if _is_source(path.relative_to(ROOT)))


def _is_source(path):
    """Whether a path is project source and not something ``.gitignore`` excludes."""
    folders = path.parts[:-1]
    return not (NOT_SOURCE_ANYWHERE & set(folders)
                or any(folders[:len(prefix)] == prefix for prefix in NOT_SOURCE_PREFIXES))


def _third_party_imports():
    """Top-level modules imported by any of the project's Python files, minus the standard library and ours."""
    files = _python_files()
    local = _local_modules(files)
    modules = set()
    for name in files:
        for node in ast.walk(ast.parse((ROOT / name).read_text())):
            if isinstance(node, ast.Import):
                modules |= {alias.name.split(".")[0] for alias in node.names}
            elif isinstance(node, ast.ImportFrom) and node.level == 0:
                modules.add(node.module.split(".")[0])
    return modules - set(sys.stdlib_module_names) - FIRST_PARTY - local - {"__future__"}


def _local_modules(files):
    """Names that resolve to this repo: every file's module name and every top-level folder.

    Scripts under tutorial/code/ and book/ import their siblings by bare name, so a fixed list of
    first-party packages goes stale whenever a module is added.
    """
    paths = [Path(name) for name in files]
    return {path.stem for path in paths} | {part for path in paths for part in path.parts[:-1]}


def test_every_third_party_import_is_a_requirement():
    runtime = _requirement_names(ROOT / "requirements.txt")
    dev = _requirement_names(ROOT / "requirements-dev.txt")
    assert runtime <= dev and {"pytest", "ruff"} <= dev - runtime
    book = ROOT / "book" / "requirements.txt"   # the PDF build's own tools (fontTools)
    allowed = dev | (_requirement_names(book) if book.exists() else set())
    missing = {name for name in _third_party_imports() if name.lower() not in allowed}  # fontTools -> fonttools
    assert not missing, f"add to requirements.txt: {sorted(missing)}"


def test_ci_runs_lint_and_tests_on_cpu_pytorch():
    ci = (ROOT / ".github" / "workflows" / "ci.yml").read_text()
    for needle in ("push:", "pull_request:", "ubuntu-latest", '"3.12"', "astral-sh/setup-uv",
                   "https://download.pytorch.org/whl/cpu", "requirements-dev.txt", "ruff check", "pytest -q",
                   "# Enable once tutorial/check_tutorial.py", "tutorial/check_tutorial.py --fresh --size tiny"):
        assert needle in ci, needle
    assert ci.index("whl/cpu") < ci.index("-r requirements-dev.txt")     # CPU torch before the rest
