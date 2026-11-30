"""The eval gate must fail on bad answers, not only on bad retrieval."""
import pytest

from ragdemo import graph
from ragdemo.evaluate import GATE, gate_failures, run_eval
from ragdemo.paths import EVAL_SET
from ragdemo.providers.scripted import ScriptedProvider
from ragdemo.text import sentences


class YesManVerifier(ScriptedProvider):
    def _verifier(self, request):
        return {"supported": True, "reason": "looks fine"}


class FirstSentenceAnswerer(YesManVerifier):
    """Answers every question with the first sentence of the top chunk: right page, wrong answer."""

    def _answerer(self, request):
        chunk = request.chunks[0]
        quote = sentences(chunk["text"])[0]
        return {"status": "answered", "answer": quote, "tool_calls": [],
                "evidence": [{"doc_id": chunk["doc_id"], "chunk_id": chunk["chunk_id"], "quote": quote}]}


def test_gate_fails_when_answers_come_from_the_right_page_but_say_the_wrong_thing():
    summary = run_eval(FirstSentenceAnswerer(), EVAL_SET)["summary"]
    assert summary["hit_at_5"] >= 0.8 and summary["citation_correctness"] >= 0.8  # the old gate passed this
    assert summary["keyword_match"] < GATE["keyword_match"]
    assert summary["gate_passed"] is False
    assert "keyword_match" in summary["gate_failures"]


def test_gate_fails_when_unanswerable_questions_are_answered(monkeypatch):
    monkeypatch.setattr(graph, "_missing_entities", lambda *args: [])  # name check off
    summary = run_eval(YesManVerifier(), EVAL_SET)["summary"]
    assert summary["hit_at_5"] >= 0.8 and summary["citation_correctness"] >= 0.8
    assert summary["refusal_correctness"] < GATE["refusal_correctness"]
    assert summary["gate_passed"] is False
    assert summary["gate_failures"] == ["refusal_correctness"]


def test_gate_covers_all_four_metrics_and_passes_on_the_unchanged_pipeline():
    assert set(GATE) == {"hit_at_5", "citation_correctness", "keyword_match", "refusal_correctness"}
    summary = run_eval(ScriptedProvider(), EVAL_SET)["summary"]
    assert summary["gate_passed"] is True and summary["gate_failures"] == []


@pytest.mark.parametrize("metric", sorted(["hit_at_5", "citation_correctness", "keyword_match",
                                           "refusal_correctness"]))
def test_each_metric_below_its_floor_fails_the_gate_on_its_own(metric):
    summary = {name: 1.0 for name in GATE}
    summary[metric] = GATE[metric] - 0.001
    assert gate_failures(summary) == [metric]


def test_metric_with_nothing_to_count_cannot_pass_the_gate():
    """A set without unanswerable questions has no refusal score; that is not a pass."""
    summary = {name: 1.0 for name in GATE} | {"refusal_correctness": None}
    assert gate_failures(summary) == ["refusal_correctness"]


def test_gate_failure_is_named_on_stderr(cli, tmp_path):
    proc = cli("eval", "--gate", "--degrade", "retrieval", "--out", tmp_path / "bad.json")
    assert proc.returncode == 1
    assert "gate FAILED" in proc.stderr and "hit_at_5" in proc.stderr
