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


def _tampering_provider(change):
    class Tampered(ScriptedProvider):
        name = "tampered"

        def complete(self, request):
            raw = super().complete(request)
            if request.role != "answerer":
                return raw
            draft = json.loads(raw)
            change(draft)
            return json.dumps(draft)
    return Tampered()


def _say_90_days(draft):
    draft["answer"] = "The free trial lasts 90 days."  # the quotes stay genuine


def _quote_one_word(draft):
    draft["evidence"][0]["quote"] = "The"
    draft["answer"] = "The"


@pytest.mark.parametrize("change", [_say_90_days, _quote_one_word], ids=lambda f: f.__name__)
def test_answer_must_consist_of_whole_quoted_sentences(tmp_path, change):
    """Genuine quotes do not excuse an answer that says something else."""
    tracer = MemoryTracer()
    deps = build_deps(tmp_path, provider=_tampering_provider(change), tracer=tracer)
    result = answer_question(deps, "x5", "How long does the free trial last?")
    assert "citation_rejected" in tracer.names()
    assert result["status"] == "refused" and result["answer"] == "" and result["citations"] == []


def test_scripted_verifier_itself_rejects_an_answer_that_is_not_its_quotes():
    from ragdemo.providers.base import ModelRequest
    chunk = {"chunk_id": "free-trial#1", "doc_id": "free-trial", "title": "Free trial",
             "heading": "Length and limits", "text": "The free trial lasts 14 days."}
    draft = {"status": "answered", "answer": "The free trial lasts 90 days.", "tool_calls": [],
             "evidence": [{"doc_id": "free-trial", "chunk_id": "free-trial#1",
                           "quote": "The free trial lasts 14 days."}]}
    request = ModelRequest("verifier", "x6", "x6:verifier", "How long does the free trial last?",
                           chunks=(chunk,), draft=draft)
    verdict = json.loads(ScriptedProvider().complete(request))
    assert verdict["supported"] is False
    draft["answer"] = "The free trial lasts 14 days."
    assert json.loads(ScriptedProvider().complete(request))["supported"] is True


def test_verifier_is_shown_only_the_cited_chunks(tmp_path):
    seen = []

    class Spy(ScriptedProvider):
        def complete(self, request):
            seen.append(request)
            return super().complete(request)

    answer_question(build_deps(tmp_path, provider=Spy()), "x7", "How long does the free trial last?")
    verifier = [r for r in seen if r.role == "verifier"][0]
    assert [c["chunk_id"] for c in verifier.chunks] == ["free-trial#1"]


def _add_unused_quote(draft):
    # A real sentence of a retrieved chunk, quoted but not used in the answer.
    draft["evidence"].append({"doc_id": "free-trial", "chunk_id": "free-trial#1",
                              "quote": "No credit card is needed to start it."})


def test_quote_the_answer_does_not_use_is_rejected(tmp_path):
    """Otherwise an unused quote would still become a citation."""
    tracer = MemoryTracer()
    deps = build_deps(tmp_path, provider=_tampering_provider(_add_unused_quote), tracer=tracer)
    result = answer_question(deps, "x8", "How long does the free trial last?")
    assert "citation_rejected" in tracer.names()
    assert result["status"] == "refused" and result["citations"] == []


def test_made_of_reports_unused_quotes():
    from ragdemo.text import unused_quotes
    assert unused_quotes("A one. B two.", ["A one.", "B two."]) == []
    assert unused_quotes("A one.", ["A one.", "B two."]) == ["B two."]
    assert unused_quotes("A one. Extra.", ["A one."]) is None  # not made of quotes at all
    assert unused_quotes("", ["A one."]) is None
