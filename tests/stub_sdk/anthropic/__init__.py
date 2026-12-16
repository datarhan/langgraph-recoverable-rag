"""A stand-in for the `anthropic` SDK, for testing ragdemo/providers/claude.py offline.

It has only what the adapter touches, with the SDK's class names, base classes and
attributes: the client, messages.create, the response's content blocks and stop_reason,
and the HTTP errors with status_code and response.headers. It never opens a connection.

STUB_MODE picks the reply: prose (default: text that is not JSON), json (the text in
STUB_TEXT), max_tokens, refusal, ratelimit (HTTP 429 with retry-after 20), ratelimit_ms
(HTTP 429 with retry-after-ms 1500 and retry-after 20), 400, 404, 500, timeout,
badresponse (APIResponseValidationError: a reply the SDK could not parse), apierror (a bare
APIError). STUB_LOG, if set, names a file that gets one JSON line per request.
"""
import json
import os
from types import SimpleNamespace


class APIError(Exception):
    pass


class APIConnectionError(APIError):
    pass


class APIResponseValidationError(APIError):
    def __init__(self, message: str, *, response=None, body=None):
        super().__init__(message)
        self.response, self.body = response, body


class APITimeoutError(APIConnectionError):
    pass


class _Response:
    def __init__(self, status_code: int, headers: dict):
        self.status_code, self.headers = status_code, headers


class APIStatusError(APIError):
    def __init__(self, message: str, *, response: _Response, body=None):
        super().__init__(message)
        self.response, self.status_code, self.body = response, response.status_code, body


class BadRequestError(APIStatusError):
    pass


class NotFoundError(APIStatusError):
    pass


class RateLimitError(APIStatusError):
    pass


class InternalServerError(APIStatusError):
    pass


def _status(cls, code: int, kind: str, headers=None):
    body = {"type": "error", "error": {"type": kind, "message": "stub"}}
    return cls(f"Error code: {code} - {body}", response=_Response(code, headers or {}), body=body)


class _Messages:
    def create(self, **request):
        if os.environ.get("STUB_LOG"):
            with open(os.environ["STUB_LOG"], "a") as log:
                log.write(json.dumps({"model": request["model"], "max_tokens": request["max_tokens"]}) + "\n")
        mode = os.environ.get("STUB_MODE", "prose")
        if mode == "ratelimit":
            raise _status(RateLimitError, 429, "rate_limit_error", {"retry-after": "20"})
        if mode == "ratelimit_ms":
            raise _status(RateLimitError, 429, "rate_limit_error", {"retry-after-ms": "1500", "retry-after": "20"})
        if mode == "badresponse":
            raise APIResponseValidationError("Data returned by API invalid for expected schema.",
                                             response=_Response(200, {}))
        if mode == "apierror":
            raise APIError("something the SDK did not expect")
        if mode == "400":
            raise _status(BadRequestError, 400, "invalid_request_error")
        if mode == "404":
            raise _status(NotFoundError, 404, "not_found_error")
        if mode == "500":
            raise _status(InternalServerError, 500, "api_error")
        if mode == "timeout":
            raise APITimeoutError("Request timed out.")
        text = {"prose": "I cannot help with that.", "json": os.environ.get("STUB_TEXT", ""),
                "max_tokens": '{"tool_call": {"tool": "search_co', "refusal": ""}[mode]
        stop_reason = mode if mode in ("max_tokens", "refusal") else "end_turn"
        blocks = [SimpleNamespace(type="thinking", thinking=""), SimpleNamespace(type="text", text=text)]
        return SimpleNamespace(content=blocks, stop_reason=stop_reason)


class Anthropic:
    def __init__(self, **options):
        self.options = options
        self.messages = _Messages()
