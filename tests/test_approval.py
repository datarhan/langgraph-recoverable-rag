"""Approval: what the reviewer is shown, approving and rejecting per id, and failing closed."""
import pytest
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from conftest import read_jsonl
from ragdemo.graph import build_graph
from ragdemo.pipeline import build_deps
from ragdemo.providers.scripted import ScriptedProvider
from ragdemo.trace import MemoryTracer


def outbox_ids(folder):
    path = folder / "outbox.jsonl"
    return [row["id"] for row in read_jsonl(path)] if path.exists() else []


def of(folder, event):
    return [row for row in read_jsonl(folder / "trace.jsonl") if row["event"] == event]


@pytest.fixture
def paused(cli, tmp_path):
    assert cli("run", "--dir", tmp_path, "--require-approval").returncode == 3
    return tmp_path


def test_approval_request_shows_the_question_the_answer_and_its_citations(paused, cli):
    request = of(paused, "approval_required")[0]
    assert request["qid"] == "q01" and request["question"] == "How long does the free trial last?"
    assert request["status"] == "answered" and "14 days" in request["answer"]
    assert request["citations"] == ["free-trial"] and request["key"]
    refused = [r for r in of(paused, "approval_required") if r["qid"] == "q28"][0]
    assert refused["status"] == "refused" and refused["answer"] == "" and refused["citations"] == []
    # and the same is printed for whoever ran the command
    listing = cli("run", "--dir", paused, "--resume").stderr
    assert "q01" in listing and "14 days" in listing and "free-trial" in listing


def test_approve_by_id_writes_only_those_rows(paused, cli):
    proc = cli("run", "--dir", paused, "--resume", "--approve", "q03", "q01")
    assert proc.returncode == 3  # 28 are still waiting
    assert sorted(outbox_ids(paused)) == ["q01", "q03"]
    assert [r["qid"] for r in of(paused, "approval_granted")] == ["q01", "q03"]
    assert of(paused, "run_paused")[-1]["pending"] == 28
    assert cli("run", "--dir", paused, "--resume", "--approve").returncode == 0
    assert len(outbox_ids(paused)) == len(set(outbox_ids(paused))) == 30


def test_reject_by_id_never_writes_that_row_and_the_decision_is_final(paused, cli):
    assert cli("run", "--dir", paused, "--resume", "--reject", "q02").returncode == 3
    assert outbox_ids(paused) == []
    rejected = of(paused, "approval_rejected")
    assert [(r["qid"], r["reason"]) for r in rejected] == [("q02", "rejected")]

    assert cli("run", "--dir", paused, "--resume", "--approve").returncode == 0
    assert "q02" not in outbox_ids(paused) and len(outbox_ids(paused)) == 29
    done = of(paused, "run_done")[-1]
    assert (done["completed"], done["rejected"], done["failed"]) == (29, 1, 0)

    late = cli("run", "--dir", paused, "--resume", "--approve", "q02")
    assert late.returncode == 0 and "q02 is not waiting for approval" in late.stderr
    assert "q02" not in outbox_ids(paused)


def test_approve_some_and_reject_some_in_one_command(paused, cli):
    assert cli("run", "--dir", paused, "--resume", "--approve", "q01", "--reject", "q02").returncode == 3
    assert outbox_ids(paused) == ["q01"]
    assert [r["qid"] for r in of(paused, "approval_rejected")] == ["q02"]


def test_reject_all_writes_nothing_and_ends_the_run(paused, cli):
    assert cli("run", "--dir", paused, "--resume", "--reject").returncode == 0
    assert outbox_ids(paused) == []
    done = of(paused, "run_done")[-1]
    assert (done["completed"], done["rejected"]) == (0, 30)


def test_resume_without_a_decision_does_not_run_the_paused_node_again(paused, cli):
    before = read_jsonl(paused / "trace.jsonl")
    assert cli("run", "--dir", paused, "--resume").returncode == 3
    added = read_jsonl(paused / "trace.jsonl")[len(before):]
    assert [row["event"] for row in added] == ["run_resume", "run_paused"]


@pytest.mark.parametrize("flags", [("--approve", "q99"), ("--reject", "nope"),
                                   ("--approve", "q01", "--reject", "q01"),
                                   ("--approve", "--reject")])
def test_bad_approval_arguments_exit_2_and_decide_nothing(paused, cli, flags):
    proc = cli("run", "--dir", paused, "--resume", *flags)
    assert proc.returncode == 2 and "Traceback" not in proc.stderr
    assert outbox_ids(paused) == [] and of(paused, "approval_rejected") == []


def test_reject_without_resume_is_a_usage_error(cli, tmp_path):
    assert cli("run", "--dir", tmp_path, "--reject").returncode == 2


@pytest.mark.parametrize("value", ["yes", "APPROVED", True, 1, {"decision": "approved"}, ["approved"], "rejected"],
                         ids=repr)
def test_only_the_exact_approval_value_lets_the_write_through(tmp_path, value):
    """The resume value is whatever the caller of the graph passes. Anything but the approval
    must leave the outbox empty: the gate fails closed."""
    tracer = MemoryTracer()
    deps = build_deps(tmp_path, ScriptedProvider(), tracer=tracer, require_approval=True)
    graph = build_graph(deps, InMemorySaver())
    thread = {"configurable": {"thread_id": "t"}}
    graph.invoke({"qid": "q", "question": "How long does the free trial last?", "deliver": True}, thread)
    payload = graph.get_state(thread).interrupts[0].value
    assert payload["question"] == "How long does the free trial last?" and "14 days" in payload["answer"]
    assert payload["citations"] == ["free-trial"] and payload["status"] == "answered"

    graph.invoke(Command(resume=value), thread)

    assert not (tmp_path / "outbox.jsonl").exists()
    assert "write" not in tracer.names() and "approval_granted" not in tracer.names()
    assert tracer.rows[-2]["event"] == "approval_rejected"
    assert tracer.rows[-2]["reason"] == ("rejected" if value == "rejected" else "invalid_resume_value")
    assert graph.get_state(thread).values["written"] is False


def test_the_exact_approval_value_writes(tmp_path):
    tracer = MemoryTracer()
    deps = build_deps(tmp_path, ScriptedProvider(), tracer=tracer, require_approval=True)
    graph = build_graph(deps, InMemorySaver())
    thread = {"configurable": {"thread_id": "t"}}
    graph.invoke({"qid": "q", "question": "How long does the free trial last?", "deliver": True}, thread)
    graph.invoke(Command(resume="approved"), thread)
    assert len(read_jsonl(tmp_path / "outbox.jsonl")) == 1 and "approval_granted" in tracer.names()
