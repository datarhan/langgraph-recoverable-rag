"""A blanket --approve covers only the writes that were shown before it was given.

The first run of a batch with --require-approval pauses each write and prints it. If the
process is killed after a write is ready but before its waiting line is printed (the
review killed it just before the approval_required event of q05), nobody has seen that
write. `run --resume --approve` must not approve it: it is shown now and waits for the
next decision. The runner records that a write was shown (a signed "shown" record in
decisions.jsonl) only after the waiting line is printed.
"""
import json
import os
import subprocess
import sys

import pytest

from conftest import REPO, new_signed_run, read_jsonl
from ragdemo.approval_key import key_id
from ragdemo.decisions import VERSION, Decisions, os_user, sign
from ragdemo.errors import DamagedRun

PAUSED, OK = 3, 0
ALL = [f"q{n:02d}" for n in range(1, 31)]

HOOK = r'''
import os, sys
from ragdemo import cli, decisions, trace

mode, qid, argv = sys.argv[1], sys.argv[2], sys.argv[3:]
if mode in ("before-the-event", "after-the-event"):
    real_emit = trace.FileTracer.emit
    def emit(self, event, **fields):
        if event == "approval_required" and fields.get("qid") == qid:
            if mode == "after-the-event":
                real_emit(self, event, **fields)  # in the trace, but the waiting line is not printed
            os._exit(77)
        return real_emit(self, event, **fields)
    trace.FileTracer.emit = emit
elif mode == "before-the-shown-record":
    real_record = decisions.Decisions.record_shown
    def record_shown(self, key, shown_qid, sha):
        if shown_qid == qid:
            os._exit(77)  # the waiting line was printed, the record of it is not on disk
        return real_record(self, key, shown_qid, sha)
    decisions.Decisions.record_shown = record_shown
sys.exit(cli.main(argv))
'''


def run_with_hook(tmp_path, mode, qid, *args):
    script = tmp_path / "hook.py"
    script.write_text(HOOK)
    env = {k: v for k, v in os.environ.items() if k != "ANTHROPIC_API_KEY"}
    env.update(PYTHONDONTWRITEBYTECODE="1", PYTHONPATH=str(REPO))
    return subprocess.run([sys.executable, str(script), mode, qid, *map(str, args)], cwd=REPO, env=env,
                          capture_output=True, text=True, timeout=60)


def rows(folder):
    path = folder / "outbox.jsonl"
    return sorted(row["id"] for row in read_jsonl(path)) if path.exists() else []


def waiting(proc, qid):
    return [line for line in proc.stderr.splitlines() if line.startswith(f"waiting {qid} ")]


@pytest.mark.parametrize("mode", ["before-the-event", "after-the-event", "before-the-shown-record"])
def test_a_write_killed_before_it_was_shown_is_not_covered_by_a_blanket_approval(cli, tmp_path, mode):
    folder = tmp_path / "run"
    assert run_with_hook(tmp_path, mode, "q05", "run", "--dir", folder, "--require-approval").returncode == 77
    approved = cli("run", "--dir", folder, "--resume", "--approve")
    assert approved.returncode == PAUSED, approved.stderr
    assert rows(folder) == ["q01", "q02", "q03", "q04"]  # shown before the command: approved
    assert "q05 is not approved: it had not been shown before this command" in approved.stderr
    assert waiting(approved, "q05") and waiting(approved, "q30")  # q06..q30 ran now and wait as well
    trace = read_jsonl(folder / "trace.jsonl")
    assert not [e for e in trace if e["event"] == "write" and e["qid"] == "q05"]
    assert [e for e in trace if e["event"] == "approval_required" and e["qid"] == "q05"]
    again = cli("run", "--dir", folder, "--resume", "--approve")
    assert again.returncode == OK, again.stderr
    assert rows(folder) == ALL


def test_a_named_approval_of_a_write_that_was_never_shown_waits_too(cli, tmp_path):
    folder = tmp_path / "run"
    assert run_with_hook(tmp_path, "before-the-event", "q05", "run", "--dir", folder,
                         "--require-approval").returncode == 77
    named = cli("run", "--dir", folder, "--resume", "--approve", "q05")
    assert named.returncode == PAUSED and rows(folder) == [] and waiting(named, "q05")
    assert cli("run", "--dir", folder, "--resume", "--approve", "q05").returncode == PAUSED
    assert rows(folder) == ["q05"]


def test_a_write_that_was_never_shown_can_be_rejected(cli, tmp_path):
    """A rejection releases nothing, so it needs nothing to have been shown."""
    folder = tmp_path / "run"
    assert run_with_hook(tmp_path, "before-the-event", "q05", "run", "--dir", folder,
                         "--require-approval").returncode == 77
    assert cli("run", "--dir", folder, "--resume", "--reject", "q05").returncode == PAUSED
    assert cli("run", "--dir", folder, "--resume", "--approve").returncode == OK
    assert rows(folder) == [qid for qid in ALL if qid != "q05"]


def test_every_approval_on_record_follows_a_record_that_its_content_was_shown(cli, tmp_path):
    folder = tmp_path / "run"
    assert cli("run", "--dir", folder, "--require-approval").returncode == PAUSED
    assert cli("run", "--dir", folder, "--resume", "--approve").returncode == OK
    seen = set()
    for record in read_jsonl(folder / "decisions.jsonl"):
        about = (record["key"], record["payload_sha256"])
        if record["kind"] == "shown":
            seen.add(about)
        else:
            assert record["decision"] == "approved" and about in seen


def test_an_approval_cannot_be_recorded_for_content_that_was_never_shown(tmp_path):
    run = new_signed_run(tmp_path)
    decisions = Decisions(tmp_path / "decisions.jsonl", run)
    with pytest.raises(ValueError, match="never shown"):
        decisions.record("k", "q01", "approved", "sha")
    decisions.record("k", "q01", "rejected", "sha")  # a rejection needs nothing shown
    assert Decisions(tmp_path / "decisions.jsonl", run).get("k", "sha") == "rejected"


def test_shown_in_this_command_is_not_shown_before_it(tmp_path):
    run = new_signed_run(tmp_path)
    decisions = Decisions(tmp_path / "decisions.jsonl", run)
    decisions.record_shown("k", "q01", "sha")
    assert not decisions.shown_before("k", "sha")
    assert Decisions(tmp_path / "decisions.jsonl", run).shown_before("k", "sha")


def test_a_signed_approval_with_no_shown_record_before_it_is_damage(tmp_path):
    """Only ragdemo, holding the key, writes these records, and it never writes an approval
    first; one in the file means the file is not what ragdemo wrote. (Swapping two records
    is caught earlier, by the chain: see test_run_head.py.)"""
    run = new_signed_run(tmp_path)
    approval = {"v": VERSION, "seq": 1, "prev": "", "kind": "decision", "run_id": run.run_id,
                "instance": run.instance, "qid": "q01", "key": "k", "payload_sha256": "sha",
                "decision": "approved", "decided_at": "2026-12-16T09:30:00Z", "decided_by": os_user(),
                "key_id": key_id(run.key)}
    approval["mac"] = sign(run.key, approval)
    path = tmp_path / "decisions.jsonl"
    path.write_text(json.dumps(approval) + "\n")
    with pytest.raises(DamagedRun, match="record 1 approves content that no earlier record says was shown"):
        Decisions(path, run)
