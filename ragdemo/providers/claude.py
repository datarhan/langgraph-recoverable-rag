"""Optional adapter for the Anthropic API. Off by default.

Tested only against a stand-in for the SDK (tests/stub_sdk), never against the live API as
part of this repository: treat it as a starting point. It costs money. Needs
`pip install anthropic` and ANTHROPIC_API_KEY.

How the outcomes of a request reach ModelCaller:
- a timeout, a connection error, or HTTP 408, 409, 429 or 5xx: TransientProviderError,
  tried again with backoff, longer if the response has a Retry-After header;
- HTTP 401, 403 or 404 (a wrong key or model name): ProviderConfigError. The command stops
  with exit 2, because every later call would fail the same way;
- any other HTTP error, and any other error of the SDK (a reply it could not parse,
  APIResponseValidationError, among them): ProviderCallFailed. Not tried again; the
  fallback provider takes it;
- a reply cut off at max_tokens, or a refusal: UnusableReply. Traced as schema_reject and
  handled like any reply that fails the schema: repair, then fallback.
"""
import math
import os

from ragdemo.providers.base import (ModelRequest, ProviderCallFailed, ProviderConfigError,
                                    TransientProviderError, UnusableReply, render_prompt)

DEFAULT_MODEL = "claude-opus-5-5"
# Thinking counts towards max_tokens, and Claude Opus 5.5 always thinks. The replies themselves
# are a few hundred tokens of JSON. The request does not stream, so the whole reply arrives at
# the end and the timeout bounds one attempt: 30 s, with max_tokens small enough that a reply
# usually fits in it. A reply that needs more is cut off (stop_reason max_tokens: repair, then
# fallback) or times out (tried again, then fallback): at most about 95 s per call.
MAX_TOKENS = 4096
TIMEOUT_S = 30.0


class ClaudeProvider:
    name = "claude"
    retry_base_s = 1.0  # backoff without a Retry-After: about 1 s, then 2 s

    def __init__(self):
        if not os.environ.get("ANTHROPIC_API_KEY"):
            raise ProviderConfigError("--provider claude needs ANTHROPIC_API_KEY to be set")
        try:
            import anthropic
        except ImportError as error:
            raise ProviderConfigError("--provider claude needs `pip install anthropic`") from error
        self._anthropic = anthropic
        # max_retries=0: retries, backoff and fallback are done (and traced) by ModelCaller.
        self._client = anthropic.Anthropic(max_retries=0, timeout=TIMEOUT_S)
        # Public: a batch run stores it in run.json, and a resume with another model exits 2.
        self.model = os.environ.get("RAGDEMO_CLAUDE_MODEL") or DEFAULT_MODEL

    def complete(self, request: ModelRequest) -> str:
        anthropic = self._anthropic
        try:
            response = self._client.messages.create(
                model=self.model,
                max_tokens=MAX_TOKENS,
                messages=[{"role": "user", "content": render_prompt(request)}],
            )
        except (anthropic.APITimeoutError, anthropic.APIConnectionError) as error:
            raise TransientProviderError(type(error).__name__) from error
        except anthropic.APIStatusError as error:
            raise _status_error(error) from error
        except anthropic.APIError as error:  # APIResponseValidationError and anything newer
            raise ProviderCallFailed(f"{type(error).__name__}: {str(error)[:200]}") from error
        text = "".join(block.text for block in response.content if block.type == "text")
        if response.stop_reason == "max_tokens":
            raise UnusableReply(f"the reply was cut off at max_tokens ({MAX_TOKENS})", text)
        if response.stop_reason == "refusal":
            raise UnusableReply("the model declined to answer (stop_reason refusal)", text)
        return text


def _status_error(error) -> Exception:
    status = getattr(error, "status_code", None)
    detail = f"HTTP {status}: {str(error)[:200]}"
    if status in (408, 409, 429) or (isinstance(status, int) and status >= 500):
        wait = _retry_after(error)
        return TransientProviderError(f"HTTP {status}" + (f" (retry-after {wait:g} s)" if wait is not None else ""),
                                      retry_after=wait)
    if status in (401, 403, 404):
        return ProviderConfigError(f"the Anthropic API refused the request ({detail}). Check "
                                   "ANTHROPIC_API_KEY and RAGDEMO_CLAUDE_MODEL")
    return ProviderCallFailed(detail)


def _retry_after(error) -> float | None:
    """Seconds from the retry-after-ms header of the response, else from Retry-After. None when
    there is neither, or when it is an HTTP date rather than a number: the normal backoff
    applies then."""
    headers = getattr(getattr(error, "response", None), "headers", None) or getattr(error, "headers", None)
    if not hasattr(headers, "get"):
        return None
    try:
        milliseconds = float(headers.get("retry-after-ms"))
        if math.isfinite(milliseconds) and milliseconds >= 0:
            return milliseconds / 1000
    except (TypeError, ValueError):
        pass
    value = headers.get("retry-after") or headers.get("Retry-After")
    try:
        seconds = float(value)
    except (TypeError, ValueError):
        return None
    return seconds if math.isfinite(seconds) and seconds >= 0 else None
