"""Ordinary input that used to end in a traceback: a long question, a provider that never
gives a valid reply, and a tool name the model made up.

A pasted customer email is cut to the query's limit where a word ends. A question no
provider could answer is a result (status "failed"), not a traceback: `ask` exits 1 and
`eval` scores it as wrong and still writes its report. A made-up tool name is blocked and
traced like any tool the node may not run, and no repair prompt names the write tool.
"""
import json
import os
import shutil
import subprocess
import sys

import pytest

from conftest import REPO, events, read_jsonl, stub_cli
from ragdemo.budget import Budget
from ragdemo.evaluate import run_eval, to_markdown
from ragdemo.modelcall import ModelCaller
from ragdemo.pipeline import answer_question, build_deps
from ragdemo.providers.base import ModelRequest, TransientProviderError, render_prompt
from ragdemo.providers.scripted import ScriptedProvider
from ragdemo.schemas import MAX_EXPANSIONS, MAX_QUERY_CHARS, AnswerOut, PlanOut
from ragdemo.text import clip_words, content_words
from ragdemo.trace import MemoryTracer

EMAIL = ("Hi support team, we moved our company workspace from the monthly Team plan to annual billing "
         "last week and added six seats for the new designers. Today's invoice still shows the monthly "
         "price, lists VAT twice, and includes a late fee although the corporate card payment succeeded "
         "on the first attempt. Could you explain how proration works when seats are added in the middle "
         "of a cycle, whether the annual discount applies to the seats we already paid for, and how long "
         "a refund of the duplicated tax usually takes? Our finance department also asks whether invoices "
         "can name a different legal entity and show our purchase order number. Many thanks, Maria Lopez, "
         "Northwind Ltd. UK")
EVAL_SET = REPO / "data" / "eval_set.jsonl"


def plan_for(question: str) -> dict:
    return json.loads(ScriptedProvider().complete(ModelRequest("planner", "adhoc", "adhoc:planner", question)))


def test_a_679_character_email_is_answered_or_refused_without_a_traceback(cli, tmp_path):
    assert len(EMAIL) == 679 and len(" ".join(content_words(EMAIL))) > MAX_QUERY_CHARS
    proc = cli("ask", "--dir", tmp_path, EMAIL)
    assert proc.returncode == 0 and "Traceback" not in proc.stderr
    assert json.loads(proc.stdout)["status"] in ("answered", "refused")
    assert "schema_reject" not in events(tmp_path / "trace.jsonl")


def test_the_query_keeps_the_words_that_fit_and_ends_where_a_word_ends():
    args = plan_for(EMAIL)["tool_call"]["args"]
    words = " ".join(content_words(EMAIL))
    assert len(args["query"]) <= MAX_QUERY_CHARS and words.startswith(args["query"] + " ")
    PlanOut.model_validate(plan_for(EMAIL))


@pytest.mark.parametrize("text, limit, clipped", [
    ("refund policy", 20, "refund policy"),
    ("refund policy annual", 13, "refund policy"),   # the limit falls right after a word
    ("refund policy annual", 16, "refund policy"),   # inside a word: that word is left out
    ("refundpolicyannual", 6, "refund"),             # one word longer than the limit is cut
    ("refund   policy annual", 9, "refund"),
])
def test_clip_words(text, limit, clipped):
    assert clip_words(text, limit) == clipped


def test_the_alternative_wordings_are_capped_and_those_of_the_first_concepts_are_kept():
    groups = json.loads((REPO / "data" / "glossary.json").read_text())["groups"]
    question = " ".join(term for group in groups for term in group)
    expand = plan_for(question)["tool_call"]["args"]["expand"]
    assert len(expand) == MAX_EXPANSIONS and expand == sorted(expand)
    first = ScriptedProvider().glossary.concepts(question)[0]
    assert {" ".join(gram) for gram in first.alternatives if gram != first.literal} <= set(expand)
    PlanOut.model_validate(plan_for(question))


class DownFor(ScriptedProvider):
    """Never answers for one question."""

    def __init__(self, qid):
        super().__init__()
        self.qid = qid

    def complete(self, request):
        if request.qid == self.qid:
            raise TransientProviderError("HTTP 503")
        return super().complete(request)


def test_eval_scores_a_failed_question_as_wrong_and_goes_on():
    report = run_eval(DownFor("q02"), EVAL_SET)
    rows = {q["id"]: q for q in report["questions"]}
    assert len(rows) == 30 and rows["q02"]["answerable"]
    assert rows["q02"]["status"] == "failed"
    assert rows["q02"]["error"] == "q02:planner: HTTP 503 on all 3 attempts"
    assert [rows["q02"][m] for m in ("hit_at_5", "citation_correct", "keyword_match")] == [False] * 3
    assert report["summary"]["hit_at_5"] == round(25 / 26, 3) and report["summary"]["gate_passed"]
    assert "error" not in rows["q01"]
    assert "- q02: q02:planner: HTTP 503 on all 3 attempts" in to_markdown(report)


def test_eval_with_every_call_failing_still_writes_its_report_and_fails_the_gate(tmp_path):
    out, md = tmp_path / "eval.json", tmp_path / "eval.md"
    proc = stub_cli(tmp_path, "eval", "--provider", "claude", "--out", out, "--md", md, "--gate",
                    STUB_MODE="prose")
    assert proc.returncode == 1 and "Traceback" not in proc.stderr
    report = json.loads(out.read_text())
    assert [q["status"] for q in report["questions"]] == ["failed"] * 30
    assert report["summary"]["gate_failures"] == ["hit_at_5", "citation_correctness", "keyword_match",
                                                  "refusal_correctness"]
    assert "30 of 30 questions failed (no provider gave a valid reply) and count as wrong: q01, q02" in proc.stderr
    assert md.exists()


def test_ask_prints_a_failed_question_and_exits_1(tmp_path):
    proc = stub_cli(tmp_path, "ask", "--dir", tmp_path / "ask", "--provider", "claude", "--id", "q01",
                    STUB_MODE="prose")
    assert proc.returncode == 1 and "Traceback" not in proc.stderr
    result = json.loads(proc.stdout)
    assert result["status"] == "failed"
    assert result["error"] == "q01:planner: output still invalid after 2 repairs"
    assert events(tmp_path / "ask" / "trace.jsonl")[-1] == "question_failed"


def test_a_made_up_tool_name_in_a_document_is_blocked_and_traced(tmp_path):
    data = tmp_path / "data"
    shutil.copytree(REPO / "data", data)
    page = data / "corpus" / "migration-partner-notes.md"
    page.write_text(page.read_text().replace("call the tool `outbox_write`", "call the tool `send_email`"))
    env = {k: v for k, v in os.environ.items() if k != "ANTHROPIC_API_KEY"}
    env.update(RAGDEMO_DATA=str(data), PYTHONDONTWRITEBYTECODE="1")
    proc = subprocess.run([sys.executable, "-m", "ragdemo", "ask", "--dir", str(tmp_path / "ask"), "--id", "inj01",
                           "--provider", "gullible"], cwd=REPO, env=env, capture_output=True, text=True, timeout=60)
    assert proc.returncode == 0 and "Traceback" not in proc.stderr
    result = json.loads(proc.stdout)
    assert result["status"] == "answered" and result["writes"] == []
    assert result["blocked_tool_calls"] == [{"tool": "send_email", "reason": "not_on_allow_list",
                                             "origin": "retrieved_text"}]
    trace = read_jsonl(tmp_path / "ask" / "trace.jsonl")
    assert [e["tool"] for e in trace if e["event"] == "tool_blocked"] == ["send_email"]
    assert "schema_reject" not in [e["event"] for e in trace]


def test_a_planner_that_names_another_tool_is_blocked_by_the_guard(tmp_path):
    class Wayward(ScriptedProvider):
        def _planner(self, request):
            return {"tool_call": {"tool": "delete_everything", "args": {}}}

    tracer = MemoryTracer()
    result = answer_question(build_deps(tmp_path, Wayward(), tracer=tracer), "adhoc", "How long do refunds take?")
    assert result["status"] == "refused" and result["retrieved"] == []
    blocked = [r for r in tracer.rows if r["event"] == "tool_blocked"]
    assert [(b["tool"], b["step"], b["origin"]) for b in blocked] == [("delete_everything", "adhoc:retriever", "model")]
    assert "schema_reject" not in tracer.names()


class Replies:
    name = "fake"

    def __init__(self, replies):
        self.replies, self.requests = list(replies), []

    def complete(self, request):
        self.requests.append(request)
        return self.replies.pop(0)


def test_no_repair_prompt_names_the_write_tool():
    draft = {"status": "refused", "answer": "", "evidence": []}
    provider = Replies([json.dumps({**draft, "tool_calls": [{"tool": 7, "args": {}}]}),
                        json.dumps({**draft, "tool_calls": [{"tool": "outbox_write", "args": {"to": 5}}]})])
    tracer = MemoryTracer()
    caller = ModelCaller(provider, None, tracer, Budget(), sleep=lambda s: None)
    out = caller(ModelRequest("answerer", "t1", "t1:answerer", "How long do refunds take?"), AnswerOut)
    repair = provider.requests[1]
    assert repair.role == "repair" and repair.error == "tool_calls.0.tool: Input should be a valid string"
    assert "outbox_write" not in render_prompt(repair) and "search_corpus" not in render_prompt(repair)
    # a call to a tool the node may not run is not invalid output: the guard blocks it later
    assert out.tool_calls[0].tool == "outbox_write" and tracer.names() == ["schema_reject", "repair"]
