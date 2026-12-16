"""Every state an approval decision can be in, against every command that can arrive next.

State of q01's write when the command arrives        plain --resume    approve           reject
S0 not paused yet (never shown)                       pause             pause             pause
S1 paused, no decision                                still waiting     write             no write, final
S2 approved, write not done (append failed / crash)   write (retry)     write             refused, no write
S3 approved, row on disk, checkpoint lost             finish, 1 row     finish, 1 row     too late, row stays
S4 approved and finished                              nothing           nothing           refused (id) / nothing (all)
S5 rejected, node not finished (crash)                finish, no write  refused, no write finish, no write
S6 rejected and finished                              nothing           refused (id) / nothing (all)   nothing
S8 decision on record is about other content          still waiting     write (new decision)   no write (new decision)
S9 approved, append wrote half a line and failed      write (retry), file whole           as S2

In S2 and S9 the failed append stops the batch (exit 6): on a full disk every later question
would fail the same way. The next --resume carries the recorded approval out.

(There was an S7, a row delivered before approval was required. It cannot happen any more:
approval is fixed when the run starts, and a resume that asks for it is refused,
test_run_recovery.py.)

A decision is one signed line of decisions.jsonl: the write's key, a hash of exactly what
the reviewer was shown, "approved" or "rejected", who and when, and an HMAC made with the
approval key (test_approval_key.py covers the signature, test_run_head.py the chain of
records). That file is the only authority.

"refused" for a named id is exit 2 before anything is done; for the all form the write is
left untouched and reported. The first recorded decision is final.
"""
import errno
import json
import os
import subprocess
import sys

import pytest

from conftest import REPO, new_signed_run, read_jsonl, signed_run_of
from ragdemo import jsonl
from ragdemo import outbox as outbox_module
from ragdemo import runner
from ragdemo.decisions import Decisions, payload_hash, sign
from ragdemo.errors import DamagedRun, StorageFailed, UsageError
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


def events_of(folder):
    return [r["event"] for r in read_jsonl(folder / "trace.jsonl")]


def run_id_of(folder):
    return json.loads((folder / "run.json").read_text())["run_id"]


def key_of(folder, qid="q01"):
    return idempotency_key(run_id_of(folder), qid, "answer")


def shown(folder, qid="q01"):
    """What the reviewer was shown for `qid`: the payload of its approval_required event."""
    event = [r for r in read_jsonl(folder / "trace.jsonl")
             if r["event"] == "approval_required" and r["qid"] == qid][-1]
    return {k: v for k, v in event.items() if k not in ("seq", "event", "step")}


def recorded(folder, qid="q01"):
    return Decisions(folder / "decisions.jsonl", signed_run_of(folder)).get(key_of(folder, qid),
                                                                            payload_hash(shown(folder, qid)))


def record(folder, decision, **changed):
    """The state a crash leaves right after a decision reached the disk and before the node ran.
    `changed` alters the payload the decision is about (as if that content had been shown)."""
    payload = {**shown(folder), **changed}
    decisions = Decisions(folder / "decisions.jsonl", signed_run_of(folder))
    decisions.record_shown(key_of(folder), "q01", payload_hash(payload))
    decisions.record(key_of(folder), "q01", decision, payload_hash(payload))


@pytest.fixture
def s0(tmp_path):
    # q01 stopped in front of its outbox node, never shown
    assert run(tmp_path, max_steps=4, require_approval=True)[0] == 4
    return tmp_path


@pytest.fixture
def s1(tmp_path):
    assert run(tmp_path, require_approval=True)[0] == PAUSED
    return tmp_path


@pytest.fixture
def s2_append_failed(s1, monkeypatch):
    def disk_full(self, *args):
        raise OSError(errno.ENOSPC, "No space left on device")
    with monkeypatch.context() as patch:
        patch.setattr(outbox_module.Outbox, "append", disk_full)
        with pytest.raises(StorageFailed, match="continue it with --resume"):
            resume(s1, approve=["q01"])
    assert rows(s1) == []  # q01 failed and the batch stopped there; q02 and q03 still wait
    assert "question_failed" in names(s1) and events_of(s1)[-1] == "run_failed"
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


# --- S0 ------------------------------------------------------------------------------------

@pytest.mark.parametrize("command", [PLAIN, APPROVE_ID, APPROVE_ALL, REJECT_ID, REJECT_ALL], ids=str)
def test_s0_a_write_nobody_has_been_shown_is_paused_whatever_the_command_says(s0, command):
    code, lines = resume(s0, **command)
    assert code == PAUSED and rows(s0) == []
    assert names(s0).count("approval_required") == 1 and "approval_rejected" not in names(s0)
    assert 'waiting q01 "How long does the free trial last?" answered [free-trial] The free trial lasts 14 days.' in lines


# --- S1 ------------------------------------------------------------------------------------

def test_s1_plain_resume_keeps_waiting(s1):
    assert resume(s1)[0] == PAUSED and rows(s1) == []


@pytest.mark.parametrize("command, written", [(APPROVE_ID, ["q01"]), (APPROVE_ALL, ["q01", "q02", "q03"])], ids=str)
def test_s1_approve_writes(s1, command, written):
    resume(s1, **command)
    assert rows(s1) == written
    assert recorded(s1) == "approved"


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


# --- S3: the row is already on disk ------------------------------------------------------------

@pytest.mark.parametrize("command", [PLAIN, APPROVE_ID, APPROVE_ALL], ids=str)
def test_delivered_row_is_finished_without_a_second_write(s3, command):
    folder = s3
    resume(folder, **command)
    assert rows(folder).count("q01") == 1
    assert names(folder)[-2:] == ["write_skipped", "step_done"]


@pytest.mark.parametrize("command", [REJECT_ID, REJECT_ALL], ids=str)
def test_rejecting_a_row_that_was_already_delivered_is_reported_as_too_late(s3, command):
    folder = s3
    code, lines = resume(folder, **command)
    assert rows(folder).count("q01") == 1  # it cannot be taken back, and the trace must not say it was
    assert "approval_rejected" not in names(folder)
    assert "rejection_too_late" in names(folder) and names(folder)[-1] == "step_done"
    assert any("q01" in line and "already delivered" in line for line in lines)
    decisions = folder / "decisions.jsonl"
    assert not decisions.exists() or '"rejected"' not in "".join(
        line for line in decisions.read_text().splitlines() if '"q01"' in line)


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


# --- S8: the decision on record is about other content ----------------------------------------

@pytest.fixture
def s8(s1):
    record(s1, "approved", answer="The free trial lasts 90 days.")  # somebody approved a different answer
    return s1


def test_s8_approval_of_other_content_does_not_release_this_content(s8):
    code, lines = resume(s8)
    assert code == PAUSED and rows(s8) == []
    assert any(line.startswith("waiting q01") for line in lines)  # still undecided, still shown


@pytest.mark.parametrize("command, written", [(APPROVE_ID, ["q01"]), (REJECT_ID, [])], ids=str)
def test_s8_a_new_decision_about_the_content_shown_is_taken(s8, command, written):
    resume(s8, **command)
    assert rows(s8) == written
    assert recorded(s8) == ("approved" if written else "rejected")


def test_node_refuses_an_approval_recorded_for_other_content(s1):
    """Below the runner: even resumed with "approved", the node checks the hash itself."""
    from langgraph.types import Command

    from ragdemo.checkpoints import open_checkpoints
    from ragdemo.graph import ApprovalMissing, build_graph
    from ragdemo.pipeline import build_deps
    from ragdemo.providers.scripted import ScriptedProvider

    record(s1, "approved", citations=["plans-and-pricing"])
    run_id = json.loads((s1 / "run.json").read_text())["run_id"]
    deps = build_deps(s1, ScriptedProvider(), run_id=run_id, require_approval=True,
                      decisions=Decisions(s1 / "decisions.jsonl", signed_run_of(s1)))
    with open_checkpoints(s1 / "checkpoints.sqlite") as checkpoints:
        graph = build_graph(deps, checkpoints.saver)
        with pytest.raises(ApprovalMissing):
            graph.invoke(Command(resume="approved"), {"configurable": {"thread_id": f"{run_id}:q01"}})
    assert rows(s1) == []


# --- S9: an append that fails half-way ----------------------------------------------------------

# The disk is faked one level below the program: os.write stores half of the line (a short
# write, which is what a full disk gives first) and the next call fails with ENOSPC. Nothing
# in ragdemo.jsonl is replaced, so its own write loop and rollback are what run.

def full_disk(monkeypatch, when=lambda data: True, rollback_fails=False, close_fails=False):
    """Make the first os.write that `when` accepts a short write followed by ENOSPC."""
    real_write, real_close = os.write, os.close
    state = {"fd": None, "done": False}

    def write(fd, data):
        data = bytes(data)
        if state["fd"] == fd:
            state["done"] = True
            raise OSError(errno.ENOSPC, os.strerror(errno.ENOSPC))
        if state["fd"] is None and not state["done"] and when(data):
            state["fd"] = fd
            return real_write(fd, data[: len(data) // 2])
        return real_write(fd, data)

    def close(fd):
        real_close(fd)
        if fd == state["fd"]:
            state["fd"] = None
            if close_fails:
                raise OSError(errno.EIO, os.strerror(errno.EIO))

    def no_truncate(fd, size):
        raise OSError(errno.EIO, os.strerror(errno.EIO))

    monkeypatch.setattr(os, "write", write)
    monkeypatch.setattr(os, "close", close)
    if rollback_fails:
        monkeypatch.setattr(os, "ftruncate", no_truncate)


def test_short_write_then_disk_full_leaves_the_file_as_it_was(tmp_path, monkeypatch):
    path = tmp_path / "rows.jsonl"
    jsonl.append_line(path, {"n": 1})
    before = path.read_bytes()
    with monkeypatch.context() as patch:
        full_disk(patch, close_fails=True)
        with pytest.raises(OSError) as raised:
            jsonl.append_line(path, {"n": 2, "text": "x" * 200})
    assert raised.value.errno == errno.ENOSPC and not isinstance(raised.value, DamagedRun)
    assert path.read_bytes() == before  # the half line is gone
    jsonl.append_line(path, {"n": 3})
    assert jsonl.load_jsonl(path) == ([{"n": 1}, {"n": 3}], 0)


def test_short_writes_are_continued_until_the_line_is_whole(tmp_path, monkeypatch):
    real_write = os.write
    monkeypatch.setattr(os, "write", lambda fd, data: real_write(fd, bytes(data)[:7]))
    jsonl.append_line(tmp_path / "rows.jsonl", {"n": 1, "text": "x" * 50})
    monkeypatch.undo()
    assert jsonl.load_jsonl(tmp_path / "rows.jsonl") == ([{"n": 1, "text": "x" * 50}], 0)


def test_disk_full_that_cannot_be_rolled_back_is_a_damaged_run_even_if_close_fails_too(tmp_path, monkeypatch):
    path = tmp_path / "rows.jsonl"
    jsonl.append_line(path, {"n": 1})
    with monkeypatch.context() as patch:
        full_disk(patch, rollback_fails=True, close_fails=True)
        with pytest.raises(DamagedRun, match="rows.jsonl"):
            jsonl.append_line(path, {"n": 2, "text": "x" * 200})
    assert jsonl.load_jsonl(path)[1] > 0  # the half line is still there, and the next start will see it


def test_s9_failed_append_leaves_no_partial_line_and_the_next_rows_are_whole(s1, monkeypatch):
    # the first outbox row, not the decision before it
    full_disk(monkeypatch, when=lambda data: b'"answer"' in data)
    with pytest.raises(StorageFailed, match=r"No space left on device: '.*outbox\.jsonl'"):
        resume(s1, approve=True)  # q01's append fails and the batch stops there
    assert (s1 / "outbox.jsonl").read_bytes() == b""  # the half line was cut off
    assert names(s1)[-1] == "question_failed" and events_of(s1)[-1] == "run_failed"
    monkeypatch.undo()
    assert resume(s1, approve=True)[0] == OK  # q01's recorded approval, and q02 and q03
    assert sorted(rows(s1)) == ["q01", "q02", "q03"]  # every line parses: nothing torn in between


def test_append_that_cannot_be_rolled_back_stops_the_batch(tmp_path, monkeypatch):
    full_disk(monkeypatch, when=lambda data: b'"answer"' in data, rollback_fails=True, close_fails=True)
    with pytest.raises(DamagedRun, match="outbox.jsonl"):  # not swallowed as a question_failed
        run(tmp_path)
    assert names(tmp_path, "q02") == []  # nothing ran after the failed write
    assert "question_failed" not in names(tmp_path)


# --- the decision record itself ---------------------------------------------------------------

def test_unknown_decision_value_in_the_file_is_damage_not_an_approval(s1):
    """Even with a valid signature: only someone holding the key could write it, and still it is
    not read as an approval."""
    record(s1, "rejected", answer="another answer")  # one genuine signed record in the file
    genuine = read_jsonl(s1 / "decisions.jsonl")[-1]
    maybe = {**genuine, "seq": genuine["seq"] + 1, "prev": genuine["mac"], "payload_sha256": payload_hash(shown(s1)),
             "decision": "maybe"}
    maybe["mac"] = sign(signed_run_of(s1).key, maybe)
    with open(s1 / "decisions.jsonl", "a") as f:
        f.write(json.dumps(maybe) + "\n")
    with pytest.raises(DamagedRun, match=r"decisions.jsonl record \d+ holds no valid decision"):
        resume(s1, approve=True)
    assert rows(s1) == []


def test_node_writes_only_on_the_exact_approval_even_if_the_record_says_something_else(tmp_path):
    from langgraph.checkpoint.memory import InMemorySaver
    from langgraph.types import Command

    from ragdemo.graph import ApprovalMissing, build_graph
    from ragdemo.pipeline import build_deps
    from ragdemo.providers.scripted import ScriptedProvider

    deps = build_deps(tmp_path, ScriptedProvider(), require_approval=True)
    deps.decisions.get = lambda key, sha: "maybe"  # as if a bad value had got past loading
    graph, thread = build_graph(deps, InMemorySaver()), {"configurable": {"thread_id": "t"}}
    graph.invoke({"qid": "q", "question": "How long does the free trial last?", "deliver": True}, thread)
    with pytest.raises(ApprovalMissing):
        graph.invoke(Command(resume="maybe"), thread)
    assert not (tmp_path / "outbox.jsonl").exists()


@pytest.mark.parametrize("leftover", ["decisions.jsonl", "outbox.jsonl", "checkpoints.sqlite"])
def test_new_run_refuses_a_folder_with_files_of_an_earlier_run(s1, leftover):
    """Keys are derived from the inputs, so a leftover decision or row would count for the new run."""
    resume(s1, approve=["q01"])
    for name in ("run.json", "decisions.jsonl", "outbox.jsonl", "checkpoints.sqlite"):
        if name != leftover:
            (s1 / name).unlink()
    with pytest.raises(UsageError, match=leftover):
        run(s1, require_approval=True)


def test_decision_is_on_disk_before_the_write_it_allows(s1, monkeypatch):
    seen = []
    real = outbox_module.Outbox.append

    def spy(self, key, row, qid, step):
        seen.append(recorded(s1, qid))
        return real(self, key, row, qid, step)

    monkeypatch.setattr(outbox_module.Outbox, "append", spy)
    resume(s1, approve=True)
    assert seen == ["approved"] * 3


def test_first_recorded_decision_wins(tmp_path):
    run = new_signed_run(tmp_path)
    decisions = Decisions(tmp_path / "decisions.jsonl", run)
    decisions.record_shown("k", "q01", "sha-a")
    decisions.record("k", "q01", "approved", "sha-a")
    with pytest.raises(ValueError):
        decisions.record("k", "q01", "rejected", "sha-a")
    with pytest.raises(ValueError):
        decisions.record("k2", "q02", "maybe", "sha-b")
    reloaded = Decisions(tmp_path / "decisions.jsonl", run)
    assert reloaded.get("k", "sha-a") == "approved" and reloaded.get("k", "sha-other") is None


def test_conflicting_named_decision_is_refused_before_anything_else_is_decided(s6):
    with pytest.raises(UsageError):
        resume(s6, approve=["q01", "q02"])
    assert rows(s6) == [] and "approval_granted" not in names(s6, "q02")


def test_the_approval_hash_covers_who_answered():
    """answered_by is shown in the waiting line and written in the row, so an approval of an
    answer from one provider must not release the same text labelled as another's."""
    payload = {"qid": "q01", "key": "k", "question": "q?", "status": "answered", "answer": "a",
               "citations": [], "answered_by": {"answerer": "scripted-fallback"}}
    relabelled = {**payload, "answered_by": {"answerer": "claude/claude-opus-5-5"}}
    assert payload_hash(payload) != payload_hash(relabelled)


def test_the_approval_hash_covers_every_field_of_the_row():
    from ragdemo.decisions import SHOWN_FIELDS
    row_fields = {"id", "status", "answer", "citations", "answered_by"}  # graph.py, the outbox node
    assert {"qid" if name == "id" else name for name in row_fields} <= set(SHOWN_FIELDS)
