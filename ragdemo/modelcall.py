"""One model call, made safe: retry, schema check, bounded repair, fallback.

    for each provider (primary, then fallback):
        ask, retrying transient errors up to MAX_ATTEMPTS with backoff
        validate the reply; if invalid, ask for a repair, at most MAX_REPAIRS times
    if both providers give up: ModelCallFailed

A switch to the fallback is never silent: it is traced, counted against --max-fallbacks,
and the provider that gave each reply is kept (ModelCaller.answered_by), so the graph can
write it into the outbox row.
"""
import hashlib
import json
import time
from dataclasses import replace
from typing import Callable, TypeVar

from pydantic import BaseModel, ValidationError

from ragdemo.budget import Budget
from ragdemo.providers.base import (ModelRequest, Provider, ProviderCallFailed, TransientProviderError,
                                    UnusableReply, render_prompt)

MAX_ATTEMPTS = 3      # tries per provider call
MAX_REPAIRS = 2       # repair requests per provider
BACKOFF_BASE_S = 0.05  # about 0.05 s, then 0.1 s, unless the provider sets retry_base_s; a demo value
RETRY_AFTER_CAP_S = 30.0  # the longest wait a provider's Retry-After can ask for

Schema = TypeVar("Schema", bound=BaseModel)


class ModelCallFailed(Exception):
    """Every provider failed for this call."""


class _GaveUp(Exception):
    """One provider is out of attempts or repairs."""


class ModelCaller:
    def __init__(self, primary: Provider, fallback: Provider | None, tracer, budget: Budget,
                 sleep: Callable[[float], None] = time.sleep, seed: str = "adhoc"):
        self.primary, self.fallback = primary, fallback
        self.tracer, self.budget, self.sleep = tracer, budget, sleep
        self.seed = seed  # the run id: spreads the backoff, the same way on every run of a batch
        self.answered_by: str | None = None  # provider_label() of whoever gave the last valid reply

    def __call__(self, request: ModelRequest, schema: type[Schema]) -> Schema:
        providers = [p for p in (self.primary, self.fallback) if p is not None]
        for position, provider in enumerate(providers):
            try:
                result = self._ask_and_validate(provider, request, schema)
            except _GaveUp as gave_up:
                if position + 1 == len(providers):
                    raise ModelCallFailed(f"{request.step}: {gave_up}") from gave_up
                self.budget.fallback()  # over --max-fallbacks: stops before the fallback answers
                self._trace("fallback", request, **{"from": provider.name},
                            to=providers[position + 1].name, reason=str(gave_up))
                continue
            self.answered_by = provider_label(provider)
            return result
        raise ModelCallFailed(f"{request.step}: no provider configured")

    def _ask_and_validate(self, provider: Provider, request: ModelRequest, schema: type[Schema]) -> Schema:
        raw = self._ask(provider, request)
        for repairs_used in range(MAX_REPAIRS + 1):
            if isinstance(raw, UnusableReply):  # cut off at max_tokens, or a refusal
                problem, raw = str(raw), raw.text
            else:
                try:
                    return schema.model_validate(json.loads(raw))
                except (json.JSONDecodeError, ValidationError) as error:
                    problem = _short(error)
            self._trace("schema_reject", request, provider=provider.name, error=problem)
            if repairs_used == MAX_REPAIRS:
                break
            self._trace("repair", request, provider=provider.name, attempt=repairs_used + 1)
            raw = self._ask(provider, replace(request, role="repair", original_role=request.task,
                                              bad_output=raw, error=problem))
        raise _GaveUp(f"output still invalid after {MAX_REPAIRS} repairs")

    def _ask(self, provider: Provider, request: ModelRequest) -> str | UnusableReply:
        for attempt in range(1, MAX_ATTEMPTS + 1):
            self.budget.check()
            try:
                raw = provider.complete(request)
            except UnusableReply as reply:
                self.budget.charge(render_prompt(request), reply.text)
                return reply
            except ProviderCallFailed as error:
                raise _GaveUp(str(error)) from error
            except TransientProviderError as error:
                if attempt == MAX_ATTEMPTS:
                    raise _GaveUp(f"{error} on all {MAX_ATTEMPTS} attempts") from error
                backoff = self._backoff(provider, request, attempt, error.retry_after)
                self._trace("retry", request, provider=provider.name, attempt=attempt,
                            backoff_s=backoff, error=str(error))
                self.sleep(backoff)
                continue
            self.budget.charge(render_prompt(request), raw)
            return raw
        raise AssertionError("unreachable")

    def _backoff(self, provider: Provider, request: ModelRequest, attempt: int,
                 retry_after: float | None) -> float:
        """Exponential backoff times a factor between 0.5 and 1.5 taken from a hash of the run
        id, the step and the attempt: calls that fail together do not all retry at the same
        moment, and the same batch waits the same on every run, so reports/fault_run.jsonl is
        byte-identical from run to run. A Retry-After from the provider is honoured, up to
        RETRY_AFTER_CAP_S."""
        base = getattr(provider, "retry_base_s", BACKOFF_BASE_S) * 2 ** (attempt - 1)
        digest = hashlib.sha256(f"{self.seed}|{request.step}|{attempt}".encode()).digest()
        wait = base * (0.5 + int.from_bytes(digest[:4], "big") / 2 ** 32)
        if retry_after is not None:
            wait = max(wait, min(retry_after, RETRY_AFTER_CAP_S))
        return round(wait, 3)

    def _trace(self, event: str, request: ModelRequest, **fields) -> None:
        self.tracer.emit(event, qid=request.qid, step=request.step, **fields)


def provider_label(provider: Provider) -> str:
    """The provider's name, with its model if it has one: "claude/claude-opus-5-5", "scripted"."""
    model = getattr(provider, "model", None)
    return f"{provider.name}/{model}" if model else provider.name


def _short(error: Exception) -> str:
    if isinstance(error, ValidationError):
        # Name only fields the schemas define. A key the model made up is not echoed:
        # this text goes into the trace and into the repair prompt.
        first = error.errors()[0]
        path = [str(p) if isinstance(p, int) or p in _KNOWN_FIELDS else "(unexpected field)"
                for p in first["loc"]]
        return f"{'.'.join(path) or 'reply'}: {first['msg']}"
    return f"not JSON: {error.msg}"


_KNOWN_FIELDS = frozenset({"tool_call", "tool", "args", "query", "k", "to", "body", "status", "answer",
                           "evidence", "doc_id", "chunk_id", "quote", "tool_calls", "supported", "reason"})
