"""Optional adapter for the Anthropic API. Off by default.

Not exercised by any test and not run against the live API as part of this
repository: treat it as a starting point. It costs money. Needs
`pip install anthropic` and ANTHROPIC_API_KEY.
"""
import os

from ragdemo.providers.base import (ModelRequest, ProviderConfigError, TransientProviderError,
                                    render_prompt)

DEFAULT_MODEL = "claude-opus-5-5"


class ClaudeProvider:
    name = "claude"

    def __init__(self):
        if not os.environ.get("ANTHROPIC_API_KEY"):
            raise ProviderConfigError("--provider claude needs ANTHROPIC_API_KEY to be set")
        try:
            import anthropic
        except ImportError as error:
            raise ProviderConfigError("--provider claude needs `pip install anthropic`") from error
        self._anthropic = anthropic
        # max_retries=0: retries, backoff and fallback are done (and traced) by ModelCaller.
        self._client = anthropic.Anthropic(max_retries=0, timeout=60.0)
        self._model = os.environ.get("RAGDEMO_CLAUDE_MODEL", DEFAULT_MODEL)

    def complete(self, request: ModelRequest) -> str:
        anthropic = self._anthropic
        try:
            response = self._client.messages.create(
                model=self._model,
                max_tokens=2000,
                messages=[{"role": "user", "content": render_prompt(request)}],
            )
        except (anthropic.APITimeoutError, anthropic.APIConnectionError, anthropic.RateLimitError) as error:
            raise TransientProviderError(type(error).__name__) from error
        except anthropic.APIStatusError as error:
            if error.status_code >= 500:
                raise TransientProviderError(f"HTTP {error.status_code}") from error
            raise
        # A refusal or an empty reply yields "", which fails the schema like any bad output.
        return "".join(block.text for block in response.content if block.type == "text")
