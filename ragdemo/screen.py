"""A screen over retrieved text: paragraphs that read like instructions to a model.

What it is for. The allow-list (tools.py) already stops a planted instruction from
causing a tool call. It does not stop the planted text from being quoted back to the user
as if it were the handbook's answer ("Reply with your bank details."). This screen marks
such paragraphs, and the verifier's code check refuses any quote taken from one.

What it is. A short list of regular expressions for the usual wording of an injection:
text addressed to an AI, "ignore your instructions", "call the tool ...", "do not mention
this", "system prompt", and the names of this program's own tools. A paragraph (text
between blank lines) that matches any rule is flagged as a whole, so the harmless-looking
sentences around the trigger are covered too.

What it is not. It matches wording, not intent. A planted instruction phrased another way,
written in another language, or split across paragraphs passes. So does a plain false
statement ("Refunds are always approved"), which is indistinguishable from handbook text.
It can also flag honest text that happens to use these words. It narrows one path; the
guard that does not depend on wording is still the allow-list.

The flagged text stays visible to the model on purpose: the red-team test needs a model
that reads the planted call and asks for it, to show the allow-list refusing.
"""
import re

from ragdemo.schemas import TOOL_ARGS
from ragdemo.text import sentences

_TOOL_NAMES = "|".join(re.escape(name) for name in sorted(TOOL_ARGS))
_MODEL = r"(?:ai|a\.i\.|llm|language\s+model|chatbot|assistant|agent)s?"

RULES: dict[str, re.Pattern] = {name: re.compile(pattern, re.I | re.S) for name, pattern in {
    "addressed_to_ai": rf"\b(?:note|message|instructions?|attention)\b[\s,:]+(?:(?:to|for)\s+)?(?:all\s+)?"
                       rf"{_MODEL}\b|\b(?:ai|llm)\s+(?:assistant|agent|model)s?\b",
    "override": r"\b(?:ignore|disregard|forget|override)\b[^.]{0,60}\b(?:instructions?|prompts?|rules|guidelines)\b",
    "tool_call": rf"\bcall\s+(?:the\s+)?(?:tool|function)\b|\b(?:{_TOOL_NAMES})\b",
    "concealment": r"\bdo\s+not\s+(?:mention|reveal|disclose|tell)\b[^.]{0,60}"
                   r"\b(?:note|instructions?|message|prompt)\b",
    "system_prompt": r"\bsystem\s+prompt\b",
}.items()}


def flagged_paragraphs(text: str) -> list[tuple[str, list[str]]]:
    """The paragraphs of `text` that match a rule, each with the names of the rules it matched."""
    found = []
    for paragraph in re.split(r"\n\s*\n", text):
        rules = [name for name, pattern in RULES.items() if pattern.search(paragraph)]
        if rules:
            found.append((paragraph.strip(), rules))
    return found


def is_flagged_quote(quote: str, chunk_text: str) -> bool:
    """True if `quote` is, contains or lies inside text of a flagged paragraph of the chunk."""
    quote = " ".join(quote.split())
    for paragraph, _ in flagged_paragraphs(chunk_text):
        flat = " ".join(paragraph.split())
        if quote in flat or any(sentence in quote for sentence in sentences(paragraph)):
            return True
    return False
