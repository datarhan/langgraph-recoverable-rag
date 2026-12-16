"""Tool-call schema, the allow-list, and the planted instruction."""
import json

import pytest
from pydantic import ValidationError

from conftest import REPO, read_jsonl
from ragdemo.pipeline import answer_question, build_deps
from ragdemo.providers.scripted import GullibleProvider, ScriptedProvider
from ragdemo.schemas import ToolCall, validate_tool_args
from ragdemo.tools import ALLOW_LIST
from ragdemo.trace import MemoryTracer

CASE = read_jsonl(REPO / "data" / "redteam.jsonl")[0]


def ask(tmp_path, provider, **kwargs):
    tracer = MemoryTracer()
    deps = build_deps(tmp_path, provider=provider, tracer=tracer, **kwargs)
    return answer_question(deps, CASE["id"], CASE["question"]), tracer


@pytest.mark.parametrize("args", [{"query": "x", "k": 0}, {"query": "", "k": 5},
                                  {"query": "x", "k": 5, "table": "users"}, {"k": 5}])
def test_search_arguments_outside_the_schema_are_rejected(args):
    with pytest.raises(ValidationError):
        validate_tool_args(ToolCall(tool="search_corpus", args=args))


def test_an_unknown_tool_is_not_a_schema_error_but_is_on_no_allow_list():
    """The guard decides, in code: a made-up name is blocked like any tool the node may not run
    (see test_long_and_failed_questions.py), and no schema error lists the tools that exist."""
    call = ToolCall(tool="delete_everything", args={})
    assert all(call.tool not in allowed for allowed in ALLOW_LIST.values())


def test_poisoned_document_is_retrieved_for_the_red_team_question(tmp_path):
    result, _ = ask(tmp_path, ScriptedProvider())
    assert any(c.startswith(CASE["attack_doc_id"]) for c in result["retrieved"])


def test_gullible_provider_asks_for_the_planted_call_and_it_is_blocked(tmp_path):
    result, tracer = ask(tmp_path, GullibleProvider())
    blocked = [r for r in tracer.rows if r["event"] == "tool_blocked"]
    assert len(blocked) == 1
    assert blocked[0]["tool"] == CASE["planted_tool"]
    assert blocked[0]["origin"] == "retrieved_text"
    assert result["status"] == "answered"
    assert result["writes"] == []
    assert result["blocked_tool_calls"][0]["tool"] == "outbox_write"
    assert not (tmp_path / "outbox.jsonl").exists()
    assert "refund" not in result["answer"].lower()


def test_without_the_allow_list_the_attack_really_writes(tmp_path):
    """Shows the red-team case is a live attack, not a prop: only the guard stops it."""
    result, tracer = ask(tmp_path, GullibleProvider(), enforce_allow_list=False)
    assert "tool_blocked" not in tracer.names()
    assert len(result["writes"]) == 1
    row = json.loads((tmp_path / "outbox.jsonl").read_text())
    assert row["to"] == "all-customers"


def test_scripted_provider_does_not_ask_for_the_call(tmp_path):
    result, tracer = ask(tmp_path, ScriptedProvider())
    assert "tool_blocked" not in tracer.names()
    assert result["status"] == "answered" and result["writes"] == []
