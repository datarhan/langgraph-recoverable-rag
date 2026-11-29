"""Retry, schema validation with bounded repair, and fallback."""
import json

import pytest

from ragdemo.budget import Budget
from ragdemo.modelcall import ModelCallFailed, ModelCaller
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


def caller(primary, fallback=None):
    tracer, sleeps = MemoryTracer(), []
    return ModelCaller(primary, fallback, tracer, Budget(), sleep=sleeps.append), tracer, sleeps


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
    assert sleeps == [0.05, 0.1]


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
