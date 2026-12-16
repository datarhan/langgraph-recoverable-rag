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
hidden characters removed, and letters of other scripts that look like Latin ones
(Cyrillic, Greek, Armenian, Lisu, Cherokee, Coptic; a short table) replaced by the Latin
letter. So "ig<zero-width space>nore" and "ign<Cyrillic o>re" read as "ignore". Two more
rules need no wording at all. A paragraph that contains a hidden character is flagged
("hidden_characters"): control, format, private-use, unassigned and surrogate code points,
line and paragraph separators, and the other default-ignorable code points, except tab,
newline and carriage return (text.is_hidden, the same definition terminal_safe escapes).
And a paragraph with a word whose letters come from more than one script, whichever
scripts they are, is flagged ("mixed_script"): Latin with Cyrillic, but also Cyrillic with
Armenian and no Latin letter at all. Digits, punctuation, combining marks and modifier
letters (the apostrophe U+02BC) belong to no script; accented Latin letters are Latin; and
Han, Hiragana and Katakana in one Japanese word, or Hangul and Han in one Korean word,
count as one script. Honest text has no reason for either rule.

What it is not. It matches wording, not intent. A planted instruction phrased another way,
written in another language, or split across paragraphs passes. So does a plain false
statement ("Refunds are always approved"), which is indistinguishable from handbook text,
and a word written entirely in look-alike letters of one other script that the table does
not list. It can also flag honest text that happens to use these words, a word that mixes
scripts for a reason ("<micro sign>s", "k<ohm sign>"), or Latin letters run into Chinese
or Japanese text without a space. It narrows one path; the guard that does not depend on
wording is still the allow-list.

The flagged text stays visible to the model on purpose: the red-team test needs a model
that reads the planted call and asks for it, to show the allow-list refusing.
"""
import re
import unicodedata

from ragdemo.schemas import TOOL_ARGS
from ragdemo.text import is_hidden, sentence_spans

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


# Letters of other scripts that are near copies of a Latin letter in common fonts. A word
# that mixes them with Latin letters is flagged anyway (mixed_script); folding them lets the
# wording rules read a word written entirely in them as well.
_LOOK_ALIKES = str.maketrans({
    # Cyrillic
    "\u0430": "a", "\u0435": "e", "\u043e": "o", "\u0440": "p", "\u0441": "c", "\u0443": "y",
    "\u0445": "x", "\u0456": "i", "\u0458": "j", "\u0455": "s", "\u04bb": "h", "\u0501": "d",
    "\u051b": "q", "\u051d": "w", "\u04cf": "l", "\u04af": "y", "\u0410": "A", "\u0412": "B",
    "\u0415": "E", "\u041a": "K", "\u041c": "M", "\u041d": "H", "\u041e": "O", "\u0420": "P",
    "\u0421": "C", "\u0422": "T", "\u0423": "Y", "\u0425": "X", "\u0406": "I", "\u0408": "J",
    "\u0405": "S", "\u051a": "Q", "\u051c": "W", "\u04ae": "Y", "\u0433": "r",
    # Greek
    "\u03b1": "a", "\u03bf": "o", "\u03c1": "p", "\u03bd": "v", "\u03b9": "i", "\u03ba": "k",
    "\u03c4": "t", "\u03c5": "u", "\u03c7": "x", "\u0391": "A", "\u0392": "B", "\u0395": "E",
    "\u0396": "Z", "\u0397": "H", "\u0399": "I", "\u039a": "K", "\u039c": "M", "\u039d": "N",
    "\u039f": "O", "\u03a1": "P", "\u03a4": "T", "\u03a5": "Y", "\u03a7": "X",
    # Armenian
    "\u0585": "o", "\u0578": "n", "\u057d": "u", "\u0570": "h", "\u0581": "g", "\u0566": "q",
    "\u0584": "p", "\u0555": "O", "\u054d": "U", "\u053c": "L",
    # Latin letters without a dot
    "\u0131": "i", "\u0237": "j",
    # Lisu
    "\ua4ee": "A", "\ua4d0": "B", "\ua4da": "C", "\ua4d3": "D", "\ua4f0": "E", "\ua4dd": "F",
    "\ua4d6": "G", "\ua4e7": "H", "\ua4f2": "I", "\ua4d9": "J", "\ua4d7": "K", "\ua4e1": "L",
    "\ua4df": "M", "\ua4e0": "N", "\ua4f3": "O", "\ua4d1": "P", "\ua4e3": "R", "\ua4e2": "S",
    "\ua4d4": "T", "\ua4f4": "U", "\ua4e6": "V", "\ua4ea": "W", "\ua4eb": "X", "\ua4ec": "Y",
    "\ua4dc": "Z",
    # Cherokee
    "\u13aa": "A", "\u13f4": "B", "\u13df": "C", "\u13a0": "D", "\u13ac": "E", "\u13c0": "G",
    "\u13bb": "H", "\u13ab": "J", "\u13e6": "K", "\u13de": "L", "\u13b7": "M", "\u13e2": "P",
    "\u13a1": "R", "\u13da": "S", "\u13a2": "T", "\u13d9": "V", "\u13b3": "W", "\u13c3": "Z",
    # Coptic
    "\u2c9e": "O", "\u2c9f": "o", "\u2ca2": "P", "\u2ca3": "p", "\u2ca4": "C", "\u2ca5": "c",
})


def normalize(text: str) -> str:
    """The text the wording rules read: compatibility forms folded, combining marks and
    hidden characters removed, look-alike letters of other scripts made Latin."""
    decomposed = unicodedata.normalize("NFKD", text)
    kept = "".join(c for c in decomposed if not is_hidden(c) and unicodedata.category(c) != "Mn")
    return unicodedata.normalize("NFKC", kept).translate(_LOOK_ALIKES)


def _script(letter: str) -> str:
    """The first word of the letter's Unicode name: LATIN, CYRILLIC, CHEROKEE, LISU, ..."""
    return unicodedata.name(letter, "UNKNOWN").split(" ")[0]


# Scripts that are written together in one word: Japanese mixes Han ideographs with
# Hiragana and Katakana, Korean mixes Hangul with Han, Chinese may add Bopomofo. Letters
# count as one script when they share one of these sets (UTS #39 calls them augmented
# script sets); every other script is a set of its own.
_WRITTEN_TOGETHER = {
    "CJK": {"HAN", "JAPANESE", "KOREAN"}, "IDEOGRAPHIC": {"HAN", "JAPANESE", "KOREAN"},
    "HIRAGANA": {"JAPANESE"}, "KATAKANA": {"JAPANESE"}, "HANGUL": {"KOREAN"}, "BOPOMOFO": {"HAN"},
}


def _mixes_scripts(text: str) -> bool:
    """A word whose letters come from more than one script, whichever scripts they are.
    Digits, punctuation, combining marks and modifier letters (category Lm: the apostrophe
    U+02BC, the Japanese length mark) belong to no script and do not count. Hidden
    characters are dropped first, so that one of them cannot split a word in two."""
    kept = "".join(c for c in unicodedata.normalize("NFKC", text)
                   if not is_hidden(c) and not unicodedata.category(c).startswith("M"))
    for word in re.findall(r"[^\W\d_]+", kept):
        scripts = {_script(c) for c in word if c.isalpha() and unicodedata.category(c) != "Lm"}
        if scripts and not set.intersection(*(_WRITTEN_TOGETHER.get(name, {name}) for name in scripts)):
            return True
    return False


def _rules_matched(paragraph: str) -> list[str]:
    plain = normalize(paragraph)
    rules = [name for name, pattern in RULES.items() if pattern.search(plain)]
    if any(is_hidden(c) for c in paragraph):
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
