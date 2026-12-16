"""Approval: what the reviewer is shown, approving and rejecting per id, and failing closed."""
import pytest
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from conftest import new_signed_run, read_jsonl
from ragdemo.decisions import Decisions, payload_hash
from ragdemo.graph import ApprovalMissing, build_graph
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
    assert late.returncode == 2 and "q02 was rejected earlier" in late.stderr
    assert "q02" not in outbox_ids(paused)
    again = cli("run", "--dir", paused, "--resume", "--reject", "q02")
    assert again.returncode == 0 and "q02 is not waiting for approval" in again.stderr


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
    """Each waiting write is shown again (waiting line and approval_required, so the trace
    says what the terminal showed), but no node runs."""
    before = read_jsonl(paused / "trace.jsonl")
    proc = cli("run", "--dir", paused, "--resume")
    assert proc.returncode == 3
    added = read_jsonl(paused / "trace.jsonl")[len(before):]
    waiting = [line for line in proc.stderr.splitlines() if line.startswith("waiting ")]
    assert [row["event"] for row in added] == ["run_resume", *["approval_required"] * len(waiting), "run_paused"]
    assert len(waiting) == 30


@pytest.mark.parametrize("flags", [("--approve", "q99"), ("--reject", "nope"),
                                   ("--approve", "q01", "--reject", "q01"),
                                   ("--approve", "--reject")])
def test_bad_approval_arguments_exit_2_and_decide_nothing(paused, cli, flags):
    proc = cli("run", "--dir", paused, "--resume", *flags)
    assert proc.returncode == 2 and "Traceback" not in proc.stderr
    assert outbox_ids(paused) == [] and of(paused, "approval_rejected") == []


def test_reject_without_resume_is_a_usage_error(cli, tmp_path):
    assert cli("run", "--dir", tmp_path, "--reject").returncode == 2


def paused_graph(tmp_path):
    tracer = MemoryTracer()
    decisions = Decisions(tmp_path / "decisions.jsonl", new_signed_run(tmp_path))
    deps = build_deps(tmp_path, ScriptedProvider(), tracer=tracer, require_approval=True, decisions=decisions)
    graph = build_graph(deps, InMemorySaver())
    thread = {"configurable": {"thread_id": "t"}}
    graph.invoke({"qid": "q", "question": "How long does the free trial last?", "deliver": True}, thread)
    payload = graph.get_state(thread).interrupts[0].value
    return graph, thread, deps, tracer, payload


def test_pause_payload_is_what_would_be_written(tmp_path):
    payload = paused_graph(tmp_path)[-1]
    assert payload["question"] == "How long does the free trial last?" and "14 days" in payload["answer"]
    assert payload["citations"] == ["free-trial"] and payload["status"] == "answered"


@pytest.mark.parametrize("value", ["approved", "yes", "APPROVED", True, 1, {"decision": "approved"}, "rejected"],
                         ids=repr)
def test_resume_value_alone_never_writes(tmp_path, value):
    """Whatever the caller of the graph passes to Command(resume=...), no decision was
    recorded, so nothing is written and the write is still undecided: the gate fails closed."""
    graph, thread, deps, tracer, payload = paused_graph(tmp_path)
    with pytest.raises(ApprovalMissing):
        graph.invoke(Command(resume=value), thread)
    assert not (tmp_path / "outbox.jsonl").exists()
    assert not {"write", "approval_granted", "approval_rejected"} & set(tracer.names())
    assert graph.get_state(thread).next == ("outbox",)


@pytest.mark.parametrize("value", ["yes", "rejected", True, ["approved"]], ids=repr)
def test_recorded_approval_still_needs_the_matching_resume_value(tmp_path, value):
    graph, thread, deps, tracer, payload = paused_graph(tmp_path)
    deps.decisions.record_shown(payload["key"], "q", payload_hash(payload))
    deps.decisions.record(payload["key"], "q", "approved", payload_hash(payload))
    with pytest.raises(ApprovalMissing):
        graph.invoke(Command(resume=value), thread)
    assert not (tmp_path / "outbox.jsonl").exists() and "write" not in tracer.names()


def test_recorded_approval_with_the_matching_resume_value_writes(tmp_path):
    graph, thread, deps, tracer, payload = paused_graph(tmp_path)
    deps.decisions.record_shown(payload["key"], "q", payload_hash(payload))
    deps.decisions.record(payload["key"], "q", "approved", payload_hash(payload))
    graph.invoke(Command(resume="approved"), thread)
    assert len(read_jsonl(tmp_path / "outbox.jsonl")) == 1 and "approval_granted" in tracer.names()


def test_recorded_rejection_ends_the_thread_without_a_write(tmp_path):
    graph, thread, deps, tracer, payload = paused_graph(tmp_path)
    deps.decisions.record(payload["key"], "q", "rejected", payload_hash(payload))
    graph.invoke(Command(resume="rejected"), thread)
    assert not (tmp_path / "outbox.jsonl").exists()
    assert tracer.rows[-2]["event"] == "approval_rejected"
    assert graph.get_state(thread).values["written"] is False
