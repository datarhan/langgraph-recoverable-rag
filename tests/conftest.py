"""Shared fixtures. Every test writes only under pytest's tmp_path."""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

sys.dont_write_bytecode = True

REPO = Path(__file__).resolve().parent.parent
IGNORED = {".git", ".venv", "__pycache__", ".pytest_cache"}


def _checkout_files() -> set[str]:
    found = set()
    for path in REPO.rglob("*"):
        parts = set(path.relative_to(REPO).parts)
        if parts & IGNORED or any(p.endswith(".egg-info") for p in parts):
            continue
        found.add(str(path.relative_to(REPO)))
    return found


@pytest.fixture(scope="session", autouse=True)
def checkout_stays_clean():
    """Fail the session if any test left a file in the checkout."""
    before = _checkout_files()
    yield
    assert _checkout_files() == before


@pytest.fixture(scope="session", autouse=True)
def approval_key_in_a_temp_folder(tmp_path_factory):
    """Approval decisions are signed with a key that lives outside the run folder, by default
    ~/.ragdemo/approval.key. The tests, and every process they start, use one in pytest's
    temp folder instead (each xdist worker has its own), so a test run never touches ~."""
    os.environ["RAGDEMO_APPROVAL_KEY_FILE"] = str(tmp_path_factory.mktemp("approval-key") / "ragdemo" / "approval.key")
    yield


def run_cli(*args: str, timeout: int = 60) -> subprocess.CompletedProcess:
    """Run `python -m ragdemo ...` the way a user would, with no API key."""
    env = {k: v for k, v in os.environ.items() if k != "ANTHROPIC_API_KEY"}
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return subprocess.run(
        [sys.executable, "-m", "ragdemo", *map(str, args)],
        cwd=REPO, env=env, capture_output=True, text=True, timeout=timeout,
    )


def read_jsonl(path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def events(path) -> list[str]:
    return [row["event"] for row in read_jsonl(path)]


@pytest.fixture
def cli():
    return run_cli


@pytest.fixture
def eval_set():
    return read_jsonl(REPO / "data" / "eval_set.jsonl")
