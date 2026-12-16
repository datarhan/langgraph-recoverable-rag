"""One model call, made safe: retry, schema check, bounded repair, fallback.

    for each provider (primary, then fallback):
        ask, retrying transient errors up to MAX_ATTEMPTS with backoff
        validate the reply; if invalid, ask for a repair, at most MAX_REPAIRS times
    if both providers give up: ModelCallFailed
"""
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
BACKOFF_BASE_S = 0.05  # 0.05 s, then 0.1 s; short because this is a demo

Schema = TypeVar("Schema", bound=BaseModel)


class ModelCallFailed(Exception):
    """Every provider failed for this call."""


class _GaveUp(Exception):
    """One provider is out of attempts or repairs."""


class ModelCaller:
    def __init__(self, primary: Provider, fallback: Provider | None, tracer, budget: Budget,
                 sleep: Callable[[float], None] = time.sleep):
        self.primary, self.fallback = primary, fallback
        self.tracer, self.budget, self.sleep = tracer, budget, sleep

    def __call__(self, request: ModelRequest, schema: type[Schema]) -> Schema:
        providers = [p for p in (self.primary, self.fallback) if p is not None]
        for position, provider in enumerate(providers):
            try:
                return self._ask_and_validate(provider, request, schema)
            except _GaveUp as gave_up:
                if position + 1 < len(providers):
                    self._trace("fallback", request, **{"from": provider.name},
                                to=providers[position + 1].name, reason=str(gave_up))
                else:
                    raise ModelCallFailed(f"{request.step}: {gave_up}") from gave_up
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
                backoff = BACKOFF_BASE_S * 2 ** (attempt - 1)
                self._trace("retry", request, provider=provider.name, attempt=attempt,
                            backoff_s=backoff, error=str(error))
                self.sleep(backoff)
                continue
            self.budget.charge(render_prompt(request), raw)
            return raw
        raise AssertionError("unreachable")

    def _trace(self, event: str, request: ModelRequest, **fields) -> None:
        self.tracer.emit(event, qid=request.qid, step=request.step, **fields)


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
