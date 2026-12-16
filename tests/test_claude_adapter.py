"""The Claude adapter against a stand-in for the SDK (tests/stub_sdk). No network, no real key.

The stand-in has the SDK's class names and attributes but answers from STUB_MODE, so these
tests check the adapter's side of the contract: the model it names and stores, what it does
with stop_reason, and how HTTP errors reach the rest of the program. They say nothing about
how well Claude would answer.
"""
import importlib
import json
import os
import subprocess
import sys

import pytest

from conftest import REPO, read_jsonl
from ragdemo.budget import Budget
from ragdemo.modelcall import ModelCaller
from ragdemo.providers.base import ModelRequest, ProviderConfigError
from ragdemo.providers.scripted import ScriptedProvider
from ragdemo.schemas import PlanOut
from ragdemo.trace import MemoryTracer

STUB = REPO / "tests" / "stub_sdk"
OK, USAGE, BUDGET = 0, 2, 4


@pytest.fixture
def claude(monkeypatch, tmp_path):
    """A ClaudeProvider built on the stand-in, in this process."""
    monkeypatch.syspath_prepend(str(STUB))
    monkeypatch.delitem(sys.modules, "anthropic", raising=False)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "not-a-real-key")
    monkeypatch.setenv("STUB_LOG", str(tmp_path / "requests.jsonl"))
    monkeypatch.delenv("RAGDEMO_CLAUDE_MODEL", raising=False)
    from ragdemo.providers import claude as module
    importlib.reload(module)
    yield module.ClaudeProvider
    sys.modules.pop("anthropic", None)


def plan(provider, tracer):
    caller = ModelCaller(provider, ScriptedProvider("scripted-fallback"), tracer, Budget(), sleep=lambda s: None)
    return caller(ModelRequest("planner", "q01", "q01:planner", "How long do refunds take?"), PlanOut)


def stub_cli(tmp_path, *args, **env_extra):
    env = {k: v for k, v in os.environ.items() if k not in ("ANTHROPIC_API_KEY", "RAGDEMO_CLAUDE_MODEL")}
    env.update(PYTHONDONTWRITEBYTECODE="1", PYTHONPATH=f"{STUB}{os.pathsep}{REPO}", ANTHROPIC_API_KEY="not-a-real-key",
               STUB_LOG=str(tmp_path / "requests.jsonl"), **env_extra)
    return subprocess.run([sys.executable, "-m", "ragdemo", *map(str, args)], cwd=REPO, env=env,
                          capture_output=True, text=True, timeout=120)


def requests_made(tmp_path):
    path = tmp_path / "requests.jsonl"
    return read_jsonl(path) if path.exists() else []


def test_run_json_stores_the_model_and_a_resume_with_another_model_exits_2(tmp_path):
    folder = tmp_path / "run"
    first = stub_cli(tmp_path, "run", "--dir", folder, "--provider", "claude", "--max-steps", "12")
    assert first.returncode == BUDGET, first.stderr
    assert json.loads((folder / "run.json").read_text())["model"] == "claude-opus-5-5"
    before = len(requests_made(tmp_path))
    switched = stub_cli(tmp_path, "run", "--dir", folder, "--resume", RAGDEMO_CLAUDE_MODEL="claude-haiku-5-5")
    assert switched.returncode == USAGE
    assert "started with model claude-opus-5-5" in switched.stderr and "claude-haiku-5-5" in switched.stderr
    assert len(requests_made(tmp_path)) == before  # not one request to the other model
    assert {r["model"] for r in requests_made(tmp_path)} == {"claude-opus-5-5"}


def test_max_tokens_is_set_with_room_for_thinking(claude, tmp_path, monkeypatch):
    monkeypatch.setenv("STUB_MODE", "json")
    monkeypatch.setenv("STUB_TEXT", json.dumps({"tool_call": {"tool": "search_corpus",
                                                              "args": {"query": "refund", "k": 5}}}))
    tracer = MemoryTracer()
    assert plan(claude(), tracer).tool_call.args["query"] == "refund"
    assert tracer.names() == []
    assert requests_made(tmp_path) == [{"model": "claude-opus-5-5", "max_tokens": 16000}]


@pytest.mark.parametrize("mode, problem", [("max_tokens", "cut off at max_tokens"),
                                           ("refusal", "declined to answer")])
def test_a_cut_off_reply_or_a_refusal_goes_through_repair_then_fallback(claude, monkeypatch, mode, problem):
    monkeypatch.setenv("STUB_MODE", mode)
    tracer = MemoryTracer()
    plan(claude(), tracer)  # answered by the fallback
    assert tracer.names() == ["schema_reject", "repair", "schema_reject", "repair", "schema_reject", "fallback"]
    assert all(problem in row["error"] for row in tracer.rows if row["event"] == "schema_reject")


def test_a_bad_request_is_not_retried_and_goes_to_the_fallback(claude, monkeypatch):
    monkeypatch.setenv("STUB_MODE", "400")
    tracer = MemoryTracer()
    plan(claude(), tracer)
    assert tracer.names() == ["fallback"]
    assert tracer.rows[0]["reason"].startswith("HTTP 400")


@pytest.mark.parametrize("mode", ["ratelimit", "500", "timeout"])
def test_rate_limits_server_errors_and_timeouts_are_retried(claude, monkeypatch, mode):
    monkeypatch.setenv("STUB_MODE", mode)
    tracer = MemoryTracer()
    plan(claude(), tracer)
    assert tracer.names() == ["retry", "retry", "fallback"]


def test_a_rate_limit_waits_as_long_as_retry_after_says(claude, monkeypatch):
    monkeypatch.setenv("STUB_MODE", "ratelimit")  # HTTP 429 with retry-after 20
    tracer = MemoryTracer()
    plan(claude(), tracer)
    retries = [row for row in tracer.rows if row["event"] == "retry"]
    assert [row["backoff_s"] for row in retries] == [20.0, 20.0]
    assert retries[0]["error"] == "HTTP 429 (retry-after 20 s)"


def test_without_retry_after_the_backoff_starts_near_one_second(claude, monkeypatch):
    monkeypatch.setenv("STUB_MODE", "500")
    tracer = MemoryTracer()
    plan(claude(), tracer)
    first, second = [row["backoff_s"] for row in tracer.rows if row["event"] == "retry"]
    assert 0.5 <= first < 1.5 and 1.0 <= second < 3.0


def test_a_batch_that_falls_back_on_every_call_says_so(tmp_path):
    folder = tmp_path / "run"
    proc = stub_cli(tmp_path, "run", "--dir", folder, "--provider", "claude", STUB_MODE="prose")
    assert proc.returncode == OK, proc.stderr
    assert ("30 of 30 rows in the outbox rest on replies from the fallback provider, not claude/claude-opus-5-5: "
            "q01 (planner, answerer, verifier)") in proc.stderr
    trace = read_jsonl(folder / "trace.jsonl")
    assert trace[-1]["event"] == "run_done" and trace[-1]["fallbacks"] == 30
    rows = read_jsonl(folder / "outbox.jsonl")
    assert {label for row in rows for label in row["answered_by"].values()} == {"scripted-fallback"}


def test_max_fallbacks_0_keeps_fallback_answers_out_of_the_outbox(tmp_path):
    folder = tmp_path / "run"
    proc = stub_cli(tmp_path, "run", "--dir", folder, "--provider", "claude", "--max-fallbacks", "0",
                    STUB_MODE="prose")
    assert proc.returncode == BUDGET
    assert read_jsonl(folder / "trace.jsonl")[-1]["kind"] == "fallbacks"
    assert not (folder / "outbox.jsonl").exists()


def test_a_wrong_model_name_stops_ask_with_exit_2_and_one_line(tmp_path):
    proc = stub_cli(tmp_path, "ask", "--dir", tmp_path / "ask", "--provider", "claude", "--id", "q01",
                    STUB_MODE="404")
    assert proc.returncode == USAGE and "Traceback" not in proc.stderr
    lines = proc.stderr.strip().splitlines()
    assert len(lines) == 1 and "refused the request (HTTP 404" in lines[0] and "RAGDEMO_CLAUDE_MODEL" in lines[0]
    assert len(requests_made(tmp_path)) == 1  # stopped at the first refusal: no retries, no fallback


def test_a_wrong_model_name_stops_a_batch_with_exit_2_and_run_failed(tmp_path):
    folder = tmp_path / "run"
    proc = stub_cli(tmp_path, "run", "--dir", folder, "--provider", "claude", STUB_MODE="404")
    assert proc.returncode == USAGE and "Traceback" not in proc.stderr
    trace = read_jsonl(folder / "trace.jsonl")
    assert trace[-1]["event"] == "run_failed" and "HTTP 404" in trace[-1]["error"]
    assert not (folder / "outbox.jsonl").exists()


def test_the_provider_refuses_to_start_without_a_key(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    from ragdemo.providers.claude import ClaudeProvider
    with pytest.raises(ProviderConfigError, match="ANTHROPIC_API_KEY"):
        ClaudeProvider()
