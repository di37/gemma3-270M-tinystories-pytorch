"""Run tests from the repo root: the code reads config/*.json with relative paths."""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))


def pytest_configure(config):
    config.addinivalue_line("markers", "slow: end-to-end runs of the training scripts (seconds to minutes)")
