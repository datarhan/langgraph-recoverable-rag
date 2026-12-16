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

The rules read a normalized copy of the paragraph (normalize() below): compatibility forms
folded (NFKC: fullwidth letters, ligatures), accents and other combining marks removed,
invisible characters removed, and Cyrillic and Greek letters that look like Latin ones
replaced by the Latin letter. So "ig<zero-width space>nore" and "ignоre" with a Cyrillic
о read as "ignore". Two more rules need no wording at all: a paragraph that contains an
invisible character (zero-width spaces and joiners, direction marks, soft hyphens, tag
characters: Unicode format and default-ignorable code points) is flagged
("hidden_characters"), and so is one with a word that mixes Latin, Cyrillic, Greek or
Armenian letters ("mixed_script"). Honest text has no reason for either.

What it is not. It matches wording, not intent. A planted instruction phrased another way,
written in another language, or split across paragraphs passes. So does a plain false
statement ("Refunds are always approved"), which is indistinguishable from handbook text.
The look-alike table is short: a letter from another script that is not in it, used in a
word of that script alone, passes. It can also flag honest text that happens to use these
words, or a word that mixes scripts for a reason ("µs"). It narrows one path; the guard
that does not depend on wording is still the allow-list.

The flagged text stays visible to the model on purpose: the red-team test needs a model
that reads the planted call and asks for it, to show the allow-list refusing.
"""
import re
import unicodedata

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


# Cyrillic and Greek letters that are near copies of a Latin letter in common fonts.
_LOOK_ALIKES = str.maketrans({
    "а": "a", "е": "e", "о": "o", "р": "p", "с": "c", "у": "y", "х": "x", "і": "i", "ј": "j",
    "ѕ": "s", "һ": "h", "ԁ": "d", "ԛ": "q", "ԝ": "w", "ӏ": "l", "ү": "y",
    "А": "A", "В": "B", "Е": "E", "К": "K", "М": "M", "Н": "H", "О": "O", "Р": "P", "С": "C",
    "Т": "T", "У": "Y", "Х": "X", "І": "I", "Ј": "J", "Ѕ": "S", "Ԛ": "Q", "Ԝ": "W", "Ү": "Y",
    "α": "a", "ο": "o", "ρ": "p", "ν": "v", "ι": "i", "κ": "k", "τ": "t", "υ": "u", "χ": "x",
    "Α": "A", "Β": "B", "Ε": "E", "Ζ": "Z", "Η": "H", "Ι": "I", "Κ": "K", "Μ": "M", "Ν": "N",
    "Ο": "O", "Ρ": "P", "Τ": "T", "Υ": "Y", "Χ": "X", "ı": "i", "ȷ": "j",
})
# Default-ignorable code points that are not of category Cf (Unicode DerivedCoreProperties).
_IGNORABLE = ((0x034F, 0x034F), (0x115F, 0x1160), (0x17B4, 0x17B5), (0x180B, 0x180F), (0x3164, 0x3164),
              (0xFE00, 0xFE0F), (0xFFA0, 0xFFA0), (0xFFF0, 0xFFF8), (0x1BCA0, 0x1BCA3),
              (0x1D173, 0x1D17A), (0xE0000, 0xE0FFF))
_SCRIPTS = frozenset({"LATIN", "CYRILLIC", "GREEK", "ARMENIAN"})


def _invisible(char: str) -> bool:
    """Takes no room on screen: format characters (zero-width space and joiners, direction
    marks, soft hyphen, byte order mark, tags) and the other default-ignorable code points."""
    code = ord(char)
    return unicodedata.category(char) == "Cf" or any(low <= code <= high for low, high in _IGNORABLE)


def normalize(text: str) -> str:
    """The text the wording rules read: compatibility forms folded, combining marks and
    invisible characters removed, look-alike Cyrillic and Greek letters made Latin."""
    decomposed = unicodedata.normalize("NFKD", text)
    kept = "".join(c for c in decomposed if not _invisible(c) and unicodedata.category(c) != "Mn")
    return unicodedata.normalize("NFKC", kept).translate(_LOOK_ALIKES)


def _mixes_scripts(text: str) -> bool:
    """A word made of letters from more than one of Latin, Cyrillic, Greek and Armenian."""
    for word in re.findall(r"[^\W\d_]+", unicodedata.normalize("NFKC", text)):
        if len({unicodedata.name(c, "").split(" ")[0] for c in word} & _SCRIPTS) > 1:
            return True
    return False


def _rules_matched(paragraph: str) -> list[str]:
    plain = normalize(paragraph)
    rules = [name for name, pattern in RULES.items() if pattern.search(plain)]
    if any(_invisible(c) for c in paragraph):
        rules.append("hidden_characters")
    if _mixes_scripts(paragraph):
        rules.append("mixed_script")
    return rules


def _flagged_spans(text: str) -> list[tuple[int, int, list[str]]]:
    """(start, end, rule names) of every paragraph of `text` that matches a rule. The
    positions are in `text` as given; only the rules read the normalized copy."""
    breaks = [(m.start(), m.end()) for m in re.finditer(r"\n\s*\n", text)]
    starts = [0] + [end for _, end in breaks]
    ends = [start for start, _ in breaks] + [len(text)]
    found = []
    for start, end in zip(starts, ends):
        rules = _rules_matched(text[start:end])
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
