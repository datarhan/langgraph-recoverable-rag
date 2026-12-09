"""A screen over retrieved text: paragraphs that read like instructions to a model.

What it is for. The allow-list (tools.py) already stops a planted instruction from
causing a tool call. It does not stop the planted text from being quoted back to the user
as if it were the handbook's answer ("Reply with your bank details."). This screen marks
such paragraphs, and the verifier's code check refuses any quote taken from one. A quote
is a whole sentence of the chunk, and a sentence does not stop at a line break, so one can
start in an honest paragraph and run on into a flagged one. The check therefore goes by
position: every sentence of the chunk that shares a character with a flagged paragraph is
refused, and quotes are compared with runs of whitespace squeezed to one space, so
spacing, tabs and line breaks make no difference.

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
from ragdemo.text import sentence_spans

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


def _flagged_spans(text: str) -> list[tuple[int, int, list[str]]]:
    """(start, end, rule names) of every paragraph of `text` that matches a rule."""
    breaks = [(m.start(), m.end()) for m in re.finditer(r"\n\s*\n", text)]
    starts = [0] + [end for _, end in breaks]
    ends = [start for start, _ in breaks] + [len(text)]
    found = []
    for start, end in zip(starts, ends):
        rules = [name for name, pattern in RULES.items() if pattern.search(text[start:end])]
        if rules:
            found.append((start, end, rules))
    return found


def flagged_paragraphs(text: str) -> list[tuple[str, list[str]]]:
    """The paragraphs of `text` that match a rule, each with the names of the rules it matched."""
    return [(text[start:end].strip(), rules) for start, end, rules in _flagged_spans(text)]


def _squeeze(text: str) -> str:
    return " ".join(text.split())


def is_flagged_quote(quote: str, chunk_text: str) -> bool:
    """True if `quote` is a sentence of the chunk that overlaps a flagged paragraph, or lies
    inside one, or contains one of those sentences. Whitespace is squeezed on both sides."""
    spans = _flagged_spans(chunk_text)
    if not spans:
        return False
    quote = _squeeze(quote)
    if any(quote in _squeeze(chunk_text[start:end]) for start, end, _ in spans):
        return True
    tainted = (_squeeze(sentence) for s_start, s_end, sentence in sentence_spans(chunk_text)
               if any(s_start < end and start < s_end for start, end, _ in spans))
    return any(sentence in quote for sentence in tainted)
