"""Retry, schema validation with bounded repair, and fallback."""
import json

import pytest

from ragdemo.budget import Budget, BudgetExceeded
from ragdemo.modelcall import RETRY_AFTER_CAP_S, ModelCallFailed, ModelCaller
from ragdemo.providers.base import ModelRequest, TransientProviderError
from ragdemo.schemas import PlanOut
from ragdemo.trace import MemoryTracer

GOOD = json.dumps({"tool_call": {"tool": "search_corpus", "args": {"query": "refund", "k": 5}}})
REQUEST = ModelRequest(role="planner", qid="t1", step="t1:planner", question="refund?")


class Fake:
    """Provider that plays back a list of outputs; an Exception in the list is raised."""

    def __init__(self, name, outputs):
        self.name, self.outputs, self.requests = name, list(outputs), []

    def complete(self, request):
        self.requests.append(request)
        item = self.outputs.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def caller(primary, fallback=None, seed="adhoc", budget=None):
    tracer, sleeps = MemoryTracer(), []
    return (ModelCaller(primary, fallback, tracer, budget or Budget(), sleep=sleeps.append, seed=seed),
            tracer, sleeps)


def test_valid_output_passes_without_events():
    call, tracer, _ = caller(Fake("p", [GOOD]))
    plan = call(REQUEST, PlanOut)
    assert plan.tool_call.args["query"] == "refund"
    assert tracer.names() == []


def test_timeout_is_retried_with_growing_backoff():
    boom = TransientProviderError("timeout")
    call, tracer, sleeps = caller(Fake("p", [boom, boom, GOOD]))
    call(REQUEST, PlanOut)
    assert tracer.names() == ["retry", "retry"]
    assert 0.025 <= sleeps[0] < 0.075 and 0.05 <= sleeps[1] < 0.15  # 0.05 s and 0.1 s, spread by 0.5 to 1.5
    assert [row["backoff_s"] for row in tracer.rows] == sleeps


def backoffs(seed="adhoc", step="t1:planner"):
    boom = TransientProviderError("timeout")
    call, _, sleeps = caller(Fake("p", [boom, boom, GOOD]), seed=seed)
    call(ModelRequest(role="planner", qid="t1", step=step, question="refund?"), PlanOut)
    return sleeps


def test_the_spread_is_the_same_on_every_run_and_differs_between_steps_and_runs():
    assert backoffs() == backoffs()  # what keeps reports/fault_run.jsonl byte-identical
    assert backoffs(step="t2:planner") != backoffs()
    assert backoffs(seed="run-other") != backoffs()


def test_retry_after_from_the_provider_is_honoured_up_to_a_cap():
    call, tracer, sleeps = caller(Fake("p", [TransientProviderError("HTTP 429", retry_after=20.0),
                                             TransientProviderError("HTTP 429", retry_after=600.0), GOOD]))
    call(REQUEST, PlanOut)
    assert sleeps == [20.0, RETRY_AFTER_CAP_S] and RETRY_AFTER_CAP_S == 30.0
    assert [row["backoff_s"] for row in tracer.rows] == sleeps


def test_who_answered_is_kept_and_a_fallback_shows():
    call, _, _ = caller(Fake("p", [GOOD]), Fake("f", [GOOD]))
    call(REQUEST, PlanOut)
    assert call.answered_by == "p"
    call, _, _ = caller(Fake("p", ["no", "no", "no"]), Fake("f", [GOOD]))
    call(REQUEST, PlanOut)
    assert call.answered_by == "f"


def test_max_fallbacks_stops_before_the_fallback_answers():
    fallback = Fake("f", [GOOD, GOOD])
    call, tracer, _ = caller(Fake("p", ["no"] * 6), fallback, budget=Budget(max_fallbacks=1))
    call(REQUEST, PlanOut)  # the first fallback is allowed
    with pytest.raises(BudgetExceeded) as cap:
        call(REQUEST, PlanOut)
    assert (cap.value.kind, cap.value.limit, cap.value.used) == ("fallbacks", 1, 2)
    assert len(fallback.requests) == 1 and tracer.names().count("fallback") == 1


def test_outage_falls_back_after_three_attempts():
    boom = TransientProviderError("503")
    primary, fallback = Fake("p", [boom, boom, boom]), Fake("f", [GOOD])
    call, tracer, _ = caller(primary, fallback)
    call(REQUEST, PlanOut)
    assert len(primary.requests) == 3
    assert tracer.names() == ["retry", "retry", "fallback"]
    assert tracer.rows[-1]["from"] == "p" and tracer.rows[-1]["to"] == "f"


def test_bad_json_is_rejected_then_repaired():
    primary = Fake("p", ["Sure! Here is the plan: {", GOOD])
    call, tracer, _ = caller(primary)
    call(REQUEST, PlanOut)
    assert tracer.names() == ["schema_reject", "repair"]
    repair = primary.requests[1]
    assert repair.role == "repair" and repair.bad_output.startswith("Sure!") and repair.error


def test_wrong_type_is_rejected_by_the_schema():
    bad = json.dumps({"tool_call": {"tool": "search_corpus", "args": {"query": "x", "k": "many"}}})
    call, tracer, _ = caller(Fake("p", [bad, GOOD]))
    call(REQUEST, PlanOut)
    assert tracer.names() == ["schema_reject", "repair"]


def test_repair_stops_after_two_tries_then_falls_back():
    primary, fallback = Fake("p", ["nope", "still nope", "no"]), Fake("f", [GOOD])
    call, tracer, _ = caller(primary, fallback)
    call(REQUEST, PlanOut)
    assert len(primary.requests) == 3  # the first output and exactly two repairs
    assert tracer.names() == ["schema_reject", "repair", "schema_reject", "repair",
                              "schema_reject", "fallback"]


def test_both_providers_failing_raises():
    boom = TransientProviderError("down")
    call, _, _ = caller(Fake("p", [boom] * 3), Fake("f", [boom] * 3))
    with pytest.raises(ModelCallFailed):
        call(REQUEST, PlanOut)


def test_every_provider_call_is_charged_to_the_budget():
    tracer = MemoryTracer()
    budget = Budget()
    ModelCaller(Fake("p", ["bad", GOOD]), None, tracer, budget, sleep=lambda s: None)(REQUEST, PlanOut)
    assert budget.calls == 2 and budget.cost_usd > 0
