"""Approval decisions are signed with a key that lives outside the run folder.

The trace shows every waiting write's key and content, so anybody who can write to the run
folder could compute an unsigned decision for it (the review did, with forge_approvals.py).
These tests forge decisions in the ways open to such a person and check that none of them
releases a write, that --approve still works and records who decided and when, and that a
key file others could read, swap or plant is refused before anything is written.
"""
import hashlib
import json
import os
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from conftest import REPO, read_jsonl
from ragdemo.approval_key import KEY_FILE_ENV, ApprovalKeyError, key_id, load_key
from ragdemo.decisions import Decisions, os_user, sign
from ragdemo.errors import DamagedRun

OK, USAGE, PAUSED, DAMAGED = 0, 2, 3, 5
SHOWN_FIELDS = ("qid", "key", "question", "status", "answer", "citations")


@pytest.fixture
def paused(cli, tmp_path):
    folder = tmp_path / "run"
    assert cli("run", "--dir", folder, "--require-approval").returncode == PAUSED
    return folder


def rows(folder):
    path = folder / "outbox.jsonl"
    return [row["id"] for row in read_jsonl(path)] if path.exists() else []


def waiting_payloads(folder):
    return [{field: event[field] for field in SHOWN_FIELDS} for event in read_jsonl(folder / "trace.jsonl")
            if event["event"] == "approval_required"]


def digest(payload):
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def forge_unsigned_approvals(folder):
    """What the review's forge_approvals.py did: an "approved" line for every waiting write,
    computed from the trace alone."""
    with open(folder / "decisions.jsonl", "a") as out:
        for payload in waiting_payloads(folder):
            out.write(json.dumps({"key": payload["key"], "qid": payload["qid"], "payload_sha256": digest(payload),
                                  "decision": "approved"}) + "\n")


def signed_approvals(folder, key: bytes, claimed_key_id: str):
    """Records in the exact format ragdemo writes, signed with `key`."""
    run_id = json.loads((folder / "run.json").read_text())["run_id"]
    with open(folder / "decisions.jsonl", "a") as out:
        for payload in waiting_payloads(folder):
            record = {"v": 2, "kind": "decision", "run_id": run_id, "qid": payload["qid"], "key": payload["key"],
                      "payload_sha256": digest(payload), "decision": "approved",
                      "decided_at": "2026-12-16T09:30:00Z", "decided_by": os_user(), "key_id": claimed_key_id}
            record["mac"] = sign(key, record)
            out.write(json.dumps(record) + "\n")


def test_unsigned_approvals_forged_from_the_trace_release_nothing(cli, paused):
    forge_unsigned_approvals(paused)
    proc = cli("run", "--dir", paused, "--resume", "--approve")
    assert proc.returncode == DAMAGED and "record 31 is not a signed decision record" in proc.stderr
    assert rows(paused) == [] and "Traceback" not in proc.stderr


def test_a_file_of_unsigned_decisions_is_not_trusted_and_not_converted(cli, paused):
    """The format of decisions.jsonl before signing: every line unsigned."""
    (paused / "decisions.jsonl").unlink()
    forge_unsigned_approvals(paused)
    before = (paused / "decisions.jsonl").read_bytes()
    for command in (["--resume"], ["--resume", "--approve"]):
        proc = cli("run", "--dir", paused, *command)
        assert proc.returncode == USAGE, proc.stderr
        assert "without a signature" in proc.stderr and "Start the run again in another --dir" in proc.stderr
        assert "Traceback" not in proc.stderr
    assert rows(paused) == []
    assert (paused / "decisions.jsonl").read_bytes() == before  # not signed after the fact


def test_unsigned_approvals_next_to_signed_decisions_are_damage(cli, paused):
    assert cli("run", "--dir", paused, "--resume", "--approve", "q01").returncode == PAUSED
    forge_unsigned_approvals(paused)
    proc = cli("run", "--dir", paused, "--resume", "--approve")
    assert proc.returncode == DAMAGED and "record 32 is not a signed decision record" in proc.stderr
    assert rows(paused) == ["q01"] and "Traceback" not in proc.stderr


@pytest.mark.parametrize("forgery", ["another_key", "this_key_id_another_key"])
def test_approvals_signed_with_another_key_release_nothing(cli, paused, forgery):
    real = load_key(paused, create=True)
    other = os.urandom(32)
    signed_approvals(paused, other, key_id(other) if forgery == "another_key" else key_id(real))
    proc = cli("run", "--dir", paused, "--resume", "--approve")
    assert proc.returncode == DAMAGED, proc.stderr
    expected = "signed with another approval key" if forgery == "another_key" else "does not carry a valid signature"
    assert expected in proc.stderr and "Traceback" not in proc.stderr
    assert rows(paused) == []


@pytest.mark.parametrize("field, value", [("decision", "approved"), ("decided_by", "mallory"),
                                          ("decided_at", "2020-01-01T00:00:00Z"), ("qid", "q02")])
def test_an_edited_decision_releases_nothing(cli, paused, field, value):
    assert cli("run", "--dir", paused, "--resume", "--reject", "q01").returncode == PAUSED
    records = read_jsonl(paused / "decisions.jsonl")
    edited = [{**r, field: value} if r["kind"] == "decision" else r for r in records]
    (paused / "decisions.jsonl").write_text("".join(json.dumps(r) + "\n" for r in edited))
    proc = cli("run", "--dir", paused, "--resume", "--approve")
    assert proc.returncode == DAMAGED and "does not carry a valid signature" in proc.stderr
    assert rows(paused) == []


def test_a_decision_from_another_run_releases_nothing(tmp_path):
    decisions = Decisions(tmp_path / "decisions.jsonl", "run-a")
    decisions.record_shown("k", "q01", "sha")
    decisions.record("k", "q01", "approved", "sha")
    with pytest.raises(DamagedRun, match=r"belongs to another run \(run-a\)"):
        Decisions(tmp_path / "decisions.jsonl", "run-b")


def test_approve_still_works_and_every_decision_says_who_and_when(cli, paused):
    started = datetime.now(timezone.utc).replace(microsecond=0)
    assert cli("run", "--dir", paused, "--resume", "--approve").returncode == OK
    assert len(rows(paused)) == 30
    key = load_key(paused, create=False)
    records = read_jsonl(paused / "decisions.jsonl")
    assert [r["kind"] for r in records] == ["shown"] * 30 + ["decision"] * 30
    for record in records[30:]:
        assert record["decision"] == "approved"
        assert record["decided_by"] == os_user() and record["key_id"] == key_id(key)
        decided = datetime.strptime(record["decided_at"], "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
        assert started - timedelta(seconds=1) <= decided <= datetime.now(timezone.utc)
    assert all(record["mac"] == sign(key, record) for record in records)
    path = Path(os.environ[KEY_FILE_ENV])
    assert path.stat().st_mode & 0o777 == 0o600 and path.parent.stat().st_mode & 0o777 == 0o700


def test_a_missing_key_is_refused_when_the_run_holds_signed_decisions(cli, paused, monkeypatch, tmp_path):
    assert cli("run", "--dir", paused, "--resume", "--approve", "q01").returncode == PAUSED
    monkeypatch.setenv(KEY_FILE_ENV, str(tmp_path / "elsewhere" / "approval.key"))
    proc = cli("run", "--dir", paused, "--resume")
    assert proc.returncode == USAGE and "there is no approval key at" in proc.stderr
    assert rows(paused) == ["q01"] and not (tmp_path / "elsewhere").exists()


def make_key(folder: Path, mode=0o600, folder_mode=0o700, size=32) -> Path:
    folder.mkdir(mode=folder_mode, parents=True)
    folder.chmod(folder_mode)
    path = folder / "approval.key"
    path.write_bytes(os.urandom(size))
    path.chmod(mode)
    return path


def bad_key(case: str, tmp_path: Path, run: Path) -> Path:
    keys = tmp_path / "keys"
    if case == "file_is_a_symlink":
        real = make_key(tmp_path / "real")
        keys.mkdir(mode=0o700)
        (keys / "approval.key").symlink_to(real)
        return keys / "approval.key"
    if case == "folder_is_a_symlink":
        real = make_key(tmp_path / "real")
        keys.symlink_to(real.parent)
        return keys / "approval.key"
    if case == "file_open_to_others":
        return make_key(keys, mode=0o644)
    if case == "folder_open_to_others":
        return make_key(keys, folder_mode=0o755)
    if case == "inside_the_run_folder":
        return run / "approval.key"
    if case == "wrong_size":
        return make_key(keys, size=16)
    if case == "not_a_file":
        keys.mkdir(mode=0o700)
        (keys / "approval.key").mkdir(mode=0o700)
        return keys / "approval.key"
    raise ValueError(case)


REFUSALS = {"file_is_a_symlink": "is a symlink", "folder_is_a_symlink": "is a symlink",
            "file_open_to_others": "chmod 600", "folder_open_to_others": "chmod 700",
            "inside_the_run_folder": "lies inside the run folder", "wrong_size": "does not hold a 32-byte key",
            "not_a_file": "is not a file"}


@pytest.mark.parametrize("case", sorted(REFUSALS))
def test_a_key_others_could_read_swap_or_plant_is_refused_before_anything_is_written(cli, paused, monkeypatch,
                                                                                    tmp_path, case):
    monkeypatch.setenv(KEY_FILE_ENV, str(bad_key(case, tmp_path, paused)))
    before = {path.name: path.read_bytes() for path in paused.iterdir() if path.is_file()}
    proc = cli("run", "--dir", paused, "--resume", "--approve")
    assert proc.returncode == USAGE, proc.stderr
    assert REFUSALS[case] in proc.stderr and "Traceback" not in proc.stderr
    assert {path.name: path.read_bytes() for path in paused.iterdir() if path.is_file()} == before


def test_a_new_run_that_requires_approval_checks_the_key_before_it_starts(cli, monkeypatch, tmp_path):
    monkeypatch.setenv(KEY_FILE_ENV, str(make_key(tmp_path / "keys", mode=0o640)))
    proc = cli("run", "--dir", tmp_path / "run", "--require-approval")
    assert proc.returncode == USAGE and "chmod 600" in proc.stderr
    assert not (tmp_path / "run" / "run.json").exists()


def test_a_key_owned_by_another_user_is_refused(tmp_path, monkeypatch):
    monkeypatch.setenv(KEY_FILE_ENV, str(make_key(tmp_path / "keys")))
    real_uid = os.getuid()
    monkeypatch.setattr(os, "getuid", lambda: real_uid + 1)
    with pytest.raises(ApprovalKeyError, match="belongs to another user"):
        load_key(tmp_path / "run", create=False)


def test_plain_runs_never_need_a_key(cli, monkeypatch, tmp_path):
    monkeypatch.setenv(KEY_FILE_ENV, str(tmp_path / "keys" / "approval.key"))
    assert cli("run", "--dir", tmp_path / "run", "--crash-after-write", "5").returncode == 70
    assert cli("run", "--dir", tmp_path / "run", "--resume").returncode == OK
    assert not (tmp_path / "keys").exists()


def test_the_default_key_is_made_in_the_home_folder_with_private_modes(tmp_path):
    home = tmp_path / "home"
    home.mkdir()
    env = {k: v for k, v in os.environ.items() if k not in ("ANTHROPIC_API_KEY", KEY_FILE_ENV)}
    env.update(HOME=str(home), PYTHONDONTWRITEBYTECODE="1")

    def cli(*args):
        return subprocess.run([sys.executable, "-m", "ragdemo", *map(str, args)], cwd=REPO, env=env,
                              capture_output=True, text=True, timeout=60)

    assert cli("run", "--dir", tmp_path / "run", "--require-approval").returncode == PAUSED
    assert cli("run", "--dir", tmp_path / "run", "--resume", "--approve").returncode == OK
    key = home / ".ragdemo" / "approval.key"
    assert key.stat().st_size == 32
    assert key.stat().st_mode & 0o777 == 0o600 and key.parent.stat().st_mode & 0o777 == 0o700
