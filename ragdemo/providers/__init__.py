"""Provider lookup by the name given on the command line."""
from ragdemo.providers.base import Provider

PROVIDER_NAMES = ("scripted", "gullible", "claude")


def make_provider(name: str) -> Provider:
    if name == "scripted":
        from ragdemo.providers.scripted import ScriptedProvider
        return ScriptedProvider()
    if name == "gullible":
        from ragdemo.providers.scripted import GullibleProvider
        return GullibleProvider()
    if name == "claude":
        from ragdemo.providers.claude import ClaudeProvider
        return ClaudeProvider()
    raise ValueError(f"unknown provider: {name}")
