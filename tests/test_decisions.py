"""Every state an approval decision can be in, against every command that can arrive next.

State of q01's write when the command arrives        plain --resume    approve           reject
S0 not paused yet (never shown)                       pause             pause             pause
S1 paused, no decision                                still waiting     write             no write, final
S2 approved, write not done (append failed / crash)   write (retry)     write             refused, no write
S3 approved, row on disk, checkpoint lost             finish, 1 row     finish, 1 row     too late, row stays
S4 approved and finished                              nothing           nothing           refused (id) / nothing (all)
S5 rejected, node not finished (crash)                finish, no write  refused, no write finish, no write
S6 rejected and finished                              nothing           refused (id) / nothing (all)   nothing
S7 delivered before approval was required             finish, 1 row     finish, 1 row     too late, row stays

"refused" for a named id is exit 2 before anything is done; for the all form the write is
left untouched and reported. The first recorded decision is final.
"""
import json
import os
import subprocess
import sys

import pytest

from conftest import REPO, read_jsonl
from ragdemo import outbox as outbox_module
from ragdemo import runner
from ragdemo.decisions import Decisions
from ragdemo.errors import UsageError
from ragdemo.evaluate import load_questions
from ragdemo.outbox import idempotency_key
from ragdemo.paths import EVAL_SET

QUESTIONS = load_questions(EVAL_SET)[:3]  # q01, q02, q03: enough to tell "this one" from "the others"
OK, INCOMPLETE, PAUSED = 0, 1, 3
PLAIN, APPROVE_ID, APPROVE_ALL, REJECT_ID, REJECT_ALL = (
    {}, {"approve": ["q01"]}, {"approve": True}, {"reject": ["q01"]}, {"reject": True})


def run(folder, **kwargs):
    lines = []
    code = runner.run_batch(folder, QUESTIONS, report=lines.append, **kwargs)
    return code, lines


def resume(folder, **kwargs):
    return run(folder, resume=True, **kwargs)


def crash_after_first_write(folder, **kwargs):
    """The same batch in a child process that is killed (os._exit) right after its first
    outbox row is on disk and before the checkpoint."""
    code = ("import sys; from ragdemo import runner; from ragdemo.evaluate import load_questions; "
            "from ragdemo.paths import EVAL_SET; "
            f"runner.run_batch(sys.argv[1], load_questions(EVAL_SET)[:3], crash_after=1, **{kwargs!r})")
    proc = subprocess.run([sys.executable, "-c", code, str(folder)], cwd=REPO, capture_output=True, text=True,
                          env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}, timeout=60)
    assert proc.returncode == 70, proc.stderr


def rows(folder):
    path = folder / "outbox.jsonl"
    return [row["id"] for row in read_jsonl(path)] if path.exists() else []


def names(folder, qid="q01"):
    return [r["event"] for r in read_jsonl(folder / "trace.jsonl") if r.get("qid") == qid]


def key_of(folder, qid="q01"):
    return idempotency_key(json.loads((folder / "run.json").read_text())["run_id"], qid, "answer")


def record(folder, decision):
    """The state a crash leaves right after a decision reached the disk and before the node ran."""
    Decisions(folder / "decisions.jsonl").record(key_of(folder), "q01", decision)


@pytest.fixture
def s0(tmp_path):
    assert run(tmp_path, max_steps=4)[0] == 4  # q01 stopped in front of its outbox node, never shown
    return tmp_path


@pytest.fixture
def s1(tmp_path):
    assert run(tmp_path, require_approval=True)[0] == PAUSED
    return tmp_path


@pytest.fixture
def s2_append_failed(s1, monkeypatch):
    def disk_full(self, *args):
        raise OSError("disk full")
    with monkeypatch.context() as patch:
        patch.setattr(outbox_module.Outbox, "append", disk_full)
        code, _ = resume(s1, approve=["q01"])
    assert code == PAUSED and rows(s1) == []  # q01 failed, q02 and q03 still wait
    assert "question_failed" in names(s1)
    return s1


@pytest.fixture
def s2_crashed_after_decision(s1):
    record(s1, "approved")
    return s1


@pytest.fixture
def s3(s1):
    crash_after_first_write(s1, resume=True, approve=["q01"])
    assert rows(s1) == ["q01"] and "step_done" not in names(s1)[-2:]
    return s1


@pytest.fixture
def s4(s1):
    assert resume(s1, approve=["q01"])[0] == PAUSED and rows(s1) == ["q01"]
    return s1


@pytest.fixture
def s5(s1):
    record(s1, "rejected")
    return s1


@pytest.fixture
def s6(s1):
    assert resume(s1, reject=["q01"])[0] == PAUSED and rows(s1) == []
    return s1


@pytest.fixture
def s7(tmp_path):
    crash_after_first_write(tmp_path)  # no approval was asked for
    assert read_jsonl(tmp_path / "outbox.jsonl")[0]["id"] == "q01"
    return tmp_path


# --- S0 ------------------------------------------------------------------------------------

@pytest.mark.parametrize("command", [PLAIN, APPROVE_ID, APPROVE_ALL, REJECT_ID, REJECT_ALL], ids=str)
def test_s0_a_write_nobody_has_been_shown_is_paused_whatever_the_command_says(s0, command):
    code, lines = resume(s0, require_approval=True, **command)
    assert code == PAUSED and rows(s0) == []
    assert names(s0).count("approval_required") == 1 and "approval_rejected" not in names(s0)
    assert any(line.startswith("waiting q01") for line in lines)


# --- S1 ------------------------------------------------------------------------------------

def test_s1_plain_resume_keeps_waiting(s1):
    assert resume(s1)[0] == PAUSED and rows(s1) == []


@pytest.mark.parametrize("command, written", [(APPROVE_ID, ["q01"]), (APPROVE_ALL, ["q01", "q02", "q03"])], ids=str)
def test_s1_approve_writes(s1, command, written):
    resume(s1, **command)
    assert rows(s1) == written
    assert Decisions(s1 / "decisions.jsonl").get(key_of(s1)) == "approved"


@pytest.mark.parametrize("command", [REJECT_ID, REJECT_ALL], ids=str)
def test_s1_reject_is_final_and_writes_nothing(s1, command):
    resume(s1, **command)
    assert rows(s1) == [] and names(s1)[-2:] == ["approval_rejected", "step_done"]
    assert resume(s1, approve=True)[0] in (OK, PAUSED) and "q01" not in rows(s1)


@pytest.mark.parametrize("first, second", [(APPROVE_ID, APPROVE_ID), (REJECT_ID, REJECT_ID),
                                           (APPROVE_ALL, APPROVE_ALL), (REJECT_ALL, REJECT_ALL)], ids=str)
def test_repeating_the_same_decision_changes_nothing(s1, first, second):
    resume(s1, **first)
    before = rows(s1), names(s1)
    resume(s1, **second)
    assert (rows(s1), names(s1)) == before


# --- S2: the reviewer's case ----------------------------------------------------------------

@pytest.mark.parametrize("state", ["s2_append_failed", "s2_crashed_after_decision"])
def test_s2_reject_after_an_approval_that_did_not_complete_writes_nothing(state, request):
    """Before the fix LangGraph replayed the stored "approved" and the row was written."""
    folder = request.getfixturevalue(state)
    with pytest.raises(UsageError, match="q01 was approved earlier"):
        resume(folder, reject=["q01"])
    assert rows(folder) == []
    code, lines = resume(folder, reject=True)  # the all form: q02 and q03 are rejected, q01 is left alone
    assert rows(folder) == [] and code == PAUSED
    assert any("q01" in line and "approved earlier" in line for line in lines)
    assert "approval_rejected" not in names(folder) and "write" not in names(folder)


@pytest.mark.parametrize("state", ["s2_append_failed", "s2_crashed_after_decision"])
@pytest.mark.parametrize("command", [PLAIN, APPROVE_ID, APPROVE_ALL], ids=str)
def test_s2_the_approved_write_is_retried_once(state, command, request):
    folder = request.getfixturevalue(state)
    resume(folder, **command)
    assert rows(folder).count("q01") == 1 and names(folder).count("write") == 1


# --- S3 and S7: the row is already on disk ----------------------------------------------------

@pytest.mark.parametrize("state", ["s3", "s7"])
@pytest.mark.parametrize("command", [PLAIN, APPROVE_ID, APPROVE_ALL], ids=str)
def test_delivered_row_is_finished_without_a_second_write(state, command, request):
    folder = request.getfixturevalue(state)
    resume(folder, require_approval=True, **command)
    assert rows(folder).count("q01") == 1
    assert names(folder)[-2:] == ["write_skipped", "step_done"]


@pytest.mark.parametrize("state", ["s3", "s7"])
@pytest.mark.parametrize("command", [REJECT_ID, REJECT_ALL], ids=str)
def test_rejecting_a_row_that_was_already_delivered_is_reported_as_too_late(state, command, request):
    folder = request.getfixturevalue(state)
    code, lines = resume(folder, require_approval=True, **command)
    assert rows(folder).count("q01") == 1  # it cannot be taken back, and the trace must not say it was
    assert "approval_rejected" not in names(folder)
    assert "rejection_too_late" in names(folder) and names(folder)[-1] == "step_done"
    assert any("q01" in line and "already delivered" in line for line in lines)
    assert Decisions(folder / "decisions.jsonl").get(key_of(folder)) != "rejected"


# --- S4 and S6: decided and finished ----------------------------------------------------------

def test_s4_reject_by_id_after_delivery_is_refused(s4):
    with pytest.raises(UsageError, match="q01 was approved earlier"):
        resume(s4, reject=["q01"])
    assert rows(s4) == ["q01"]


def test_s4_other_commands_leave_a_finished_write_alone(s4):
    for command in (PLAIN, APPROVE_ID, REJECT_ALL):
        before = names(s4)
        resume(s4, **command)
        assert rows(s4) == ["q01"] and names(s4) == before


def test_s6_approve_by_id_after_a_rejection_is_refused(s6):
    with pytest.raises(UsageError, match="q01 was rejected earlier"):
        resume(s6, approve=["q01"])
    assert rows(s6) == []


def test_s6_other_commands_leave_a_rejected_write_rejected(s6):
    for command in (PLAIN, REJECT_ID, APPROVE_ALL):
        resume(s6, **command)
        assert "q01" not in rows(s6) and names(s6).count("approval_rejected") == 1


# --- S5 -------------------------------------------------------------------------------------

@pytest.mark.parametrize("command", [PLAIN, REJECT_ID, REJECT_ALL], ids=str)
def test_s5_recorded_rejection_is_carried_out(s5, command):
    resume(s5, **command)
    assert rows(s5) == [] and names(s5)[-2:] == ["approval_rejected", "step_done"]


def test_s5_approve_after_a_recorded_rejection_writes_nothing(s5):
    with pytest.raises(UsageError, match="q01 was rejected earlier"):
        resume(s5, approve=["q01"])
    code, lines = resume(s5, approve=True)  # all form: the others are written, q01 is left alone
    assert rows(s5) == ["q02", "q03"]
    assert any("q01" in line and "rejected earlier" in line for line in lines)


# --- the decision record itself ---------------------------------------------------------------

def test_decision_is_on_disk_before_the_write_it_allows(s1, monkeypatch):
    seen = []
    real = outbox_module.Outbox.append

    def spy(self, key, *args):
        seen.append(Decisions(s1 / "decisions.jsonl").get(key))
        return real(self, key, *args)

    monkeypatch.setattr(outbox_module.Outbox, "append", spy)
    resume(s1, approve=True)
    assert seen == ["approved"] * 3


def test_first_recorded_decision_wins(tmp_path):
    decisions = Decisions(tmp_path / "decisions.jsonl")
    decisions.record("k", "q01", "approved")
    with pytest.raises(ValueError):
        decisions.record("k", "q01", "rejected")
    with pytest.raises(ValueError):
        decisions.record("k2", "q02", "maybe")
    assert Decisions(tmp_path / "decisions.jsonl").get("k") == "approved"


def test_conflicting_named_decision_is_refused_before_anything_else_is_decided(s6):
    with pytest.raises(UsageError):
        resume(s6, approve=["q01", "q02"])
    assert rows(s6) == [] and "approval_granted" not in names(s6, "q02")
