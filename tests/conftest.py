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
    """Every batch run is signed with a key that lives outside the run folder, by default
    ~/.ragdemo/approval.key, and keeps its head next to it. The tests, and every process
    they start, use a key in pytest's temp folder instead (each xdist worker has its own),
    so a test run never touches ~."""
    os.environ["RAGDEMO_APPROVAL_KEY_FILE"] = str(tmp_path_factory.mktemp("approval-key") / "ragdemo" / "approval.key")
    yield


def signed_run_of(folder):
    """The signed run in `folder`, checked the way a resume checks it."""
    from ragdemo import manifest
    from ragdemo.approval_key import key_file, load_key

    stored = manifest.read(folder)
    return manifest.verify(folder, stored, load_key(folder, create=False), key_file())


def new_signed_run(folder, run_id="run-test"):
    """A signed run with no run.json, for tests that drive Decisions or the graph directly."""
    import secrets

    from ragdemo.approval_key import key_file, load_key
    from ragdemo.runhead import RunHead, SignedRun

    key = load_key(folder, create=True)
    stored = {"run_id": run_id, "instance": secrets.token_hex(16), "mac": "0" * 64}
    head = RunHead.create(key_file(), stored, folder)
    return SignedRun(run_id, stored["instance"], key, key_file(), head)


def run_cli(*args: str, timeout: int = 60) -> subprocess.CompletedProcess:
    """Run `python -m ragdemo ...` the way a user would, with no API key."""
    env = {k: v for k, v in os.environ.items() if k != "ANTHROPIC_API_KEY"}
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return subprocess.run(
        [sys.executable, "-m", "ragdemo", *map(str, args)],
        cwd=REPO, env=env, capture_output=True, text=True, timeout=timeout,
    )


STUB = REPO / "tests" / "stub_sdk"  # a stand-in for the anthropic SDK; no network


def stub_cli(tmp_path, *args, **env_extra) -> subprocess.CompletedProcess:
    """Run `python -m ragdemo ...` with the stand-in SDK first on the path and a fake key.
    STUB_MODE (in `env_extra`) says how the stand-in answers."""
    env = {k: v for k, v in os.environ.items() if k not in ("ANTHROPIC_API_KEY", "RAGDEMO_CLAUDE_MODEL")}
    env.update(PYTHONDONTWRITEBYTECODE="1", PYTHONPATH=f"{STUB}{os.pathsep}{REPO}", ANTHROPIC_API_KEY="not-a-real-key",
               STUB_LOG=str(tmp_path / "requests.jsonl"), **env_extra)
    return subprocess.run([sys.executable, "-m", "ragdemo", *map(str, args)], cwd=REPO, env=env,
                          capture_output=True, text=True, timeout=120)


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
