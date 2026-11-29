"""The four-node graph on single questions."""
import json

import pytest

from conftest import REPO, read_jsonl
from ragdemo.budget import Budget, BudgetExceeded
from ragdemo.paths import CORPUS_DIR
from ragdemo.pipeline import answer_question, build_deps
from ragdemo.providers.scripted import ScriptedProvider
from ragdemo.trace import MemoryTracer

ANSWERABLE = [r for r in read_jsonl(REPO / "data" / "eval_set.jsonl") if r["answerable"]]


@pytest.fixture(scope="module")
def deps(tmp_path_factory):
    return build_deps(tmp_path_factory.mktemp("pipeline"), provider=ScriptedProvider())


@pytest.mark.parametrize("row", ANSWERABLE, ids=lambda r: r["id"])
def test_answerable_question_is_answered_from_an_expected_document(deps, row):
    result = answer_question(deps, row["id"], row["question"])
    assert result["status"] == "answered"
    assert set(result["citations"]) & set(row["expected_doc_ids"])
    for doc_id in result["citations"]:
        assert (CORPUS_DIR / f"{doc_id}.md").is_file()


def test_every_quote_is_verbatim_text_of_the_cited_file(deps):
    for row in ANSWERABLE[:10]:
        for ev in answer_question(deps, row["id"], row["question"])["evidence"]:
            assert ev["quote"] in (CORPUS_DIR / f"{ev['doc_id']}.md").read_text()


def test_question_outside_the_handbook_is_refused(deps):
    result = answer_question(deps, "adhoc", "What is the capital of Mars?")
    assert result["status"] == "refused"
    assert result["citations"] == [] and result["answer"] == ""
    assert result["refusal_reason"]


def test_steps_are_traced_once_each_in_graph_order(tmp_path):
    tracer = MemoryTracer()
    deps = build_deps(tmp_path, provider=ScriptedProvider(), tracer=tracer)
    answer_question(deps, "x1", "How long does the free trial last?")
    done = [r["step"] for r in tracer.rows if r["event"] == "step_done"]
    assert done == ["x1:planner", "x1:retriever", "x1:answerer", "x1:verifier"]


class LyingProvider(ScriptedProvider):
    """Cites a document that was never retrieved, as a hallucinating model might."""
    name = "liar"

    def complete(self, request):
        raw = super().complete(request)
        if request.role != "answerer":
            return raw
        draft = json.loads(raw)
        draft["evidence"] = [{"doc_id": "security-overview", "chunk_id": "security-overview#9",
                              "quote": "The free trial lasts 90 days."}]
        draft["answer"] = "The free trial lasts 90 days."
        return json.dumps(draft)


def test_citation_that_was_not_retrieved_turns_into_a_refusal(tmp_path):
    tracer = MemoryTracer()
    deps = build_deps(tmp_path, provider=LyingProvider(), tracer=tracer)
    result = answer_question(deps, "x2", "How long does the free trial last?")
    assert "citation_rejected" in tracer.names()
    assert result["status"] == "refused" and result["refusal_reason"] == "citation_rejected"
    assert result["citations"] == []


def test_step_cap_stops_the_graph(tmp_path):
    tracer = MemoryTracer()
    deps = build_deps(tmp_path, provider=ScriptedProvider(), tracer=tracer, budget=Budget(max_steps=2))
    with pytest.raises(BudgetExceeded):
        answer_question(deps, "x3", "How long does the free trial last?")
    assert tracer.names().count("step_done") == 2


def test_cost_cap_stops_the_graph(tmp_path):
    deps = build_deps(tmp_path, provider=ScriptedProvider(), budget=Budget(max_cost_usd=0.0001))
    with pytest.raises(BudgetExceeded) as err:
        answer_question(deps, "x4", "How long does the free trial last?")
    assert err.value.kind == "cost"
