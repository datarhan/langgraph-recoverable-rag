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

The rules read a screening copy of the paragraph, made in five steps. The copy is used
for flagging only; the text that is stored, shown and quoted is never changed.
1. NFKC: compatibility forms folded (fullwidth letters, ligatures, superscripts).
2. Hidden characters removed (text.is_hidden, the same set terminal_safe escapes:
   control, format, private-use, unassigned and surrogate code points, line and paragraph
   separators and the other default-ignorable code points, except tab, newline and
   carriage return). If there was one, the paragraph is flagged ("hidden_characters").
   Three kinds that honest text carries are dropped first without flagging: soft hyphens,
   a variation selector right after a symbol, and a zero-width joiner between two emoji.
3. Every remaining modifier letter (category Lm: the apostrophe U+02BC, the Japanese
   length mark) and combining mark (Mn, Mc, Me) removed, so a word they were put into
   reads as one word again. If one sat between two letters of a word, the paragraph is
   flagged ("modifier_in_word").
4. Look-alikes folded: accents taken off letters, and letters of other scripts that look
   like Latin ones (Cyrillic, Greek, Armenian, Lisu, Cherokee, Coptic; a short table)
   replaced by the Latin letter.
5. The wording rules run on the result. So "ig<zero-width space>nore", "ig<U+02BC>nore"
   and "ign<Cyrillic o>re" all read as "ignore".
One more rule reads the copy after step 3: a word whose base letters (Lu, Ll, Lt, Lo) come
from more than one script, whichever scripts they are, is flagged ("mixed_script"): Latin
with Cyrillic, but also Cyrillic with Armenian and no Latin letter at all. Accented Latin
letters are Latin, and Han, Hiragana and Katakana in one Japanese word, or Hangul and Han
in one Korean word, count as one script. And one more reads the same copy: a word with a
Latin letter that is not a plain or accented ASCII letter (script g, dotless i, l with stroke,
a small capital), even in a word made only of them, or a letter of another script next to an
ASCII letter, or any character between two
letters or digits other than a space, the underscore and - ' . , / : & + @ # and the
typographic apostrophe and hyphen, is flagged ("lookalike_in_word"). These two are
allow-lists: they do not depend on knowing which look-alike is used.

What it is not. It is a heuristic for English text. It matches wording, not intent: a
planted instruction worded another way, written in another language, or split across
paragraphs passes, and so does a plain false statement ("Refunds are always approved"),
which is indistinguishable from handbook text, or a word written entirely in look-alike
letters of one other script that the table does not list. Look-alike sets nobody has listed
yet will get past it: each review so far has found a new one. It flags honest text too: text
that happens to use these words, a word that mixes scripts for a reason ("<micro sign>s",
"k<ohm sign>"), Latin letters run into Chinese or Japanese text without a space, and in
other languages the marks inside words that step 3 flags (Hindi and Thai vowel signs, the
Japanese length and iteration marks, Arabic and Hebrew vowel points). The control that
stops a planted instruction from causing a write is the per-node allow-list, not this
screen.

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


_BASE_LETTERS = frozenset({"Lu", "Ll", "Lt", "Lo"})
_SOFT_HYPHEN, _ZWJ, _VARIATION_SELECTORS = "\u00ad", "\u200d", frozenset("\ufe0e\ufe0f")


def _is_emoji(char: str) -> bool:
    return unicodedata.category(char) == "So"


def _without_benign_invisibles(text: str) -> str:
    """Drop the invisible characters honest text carries, so they do not flag it: soft hyphens
    (hyphenation hints, common in text pasted from web pages), a text or emoji variation
    selector right after a symbol (U+2764 U+FE0F), and a zero-width joiner between two emoji
    (woman, ZWJ, laptop). The same characters anywhere else still count as hidden.

    Only the original neighbours count, never what is left after dropping: one selector directly
    after a symbol, and one joiner directly between two emoji (the first may carry its one
    selector). A second selector in a row, or a selector behind a soft hyphen, stays and flags."""
    def emoji_at(index: int) -> bool:
        return 0 <= index < len(text) and _is_emoji(text[index])

    def emoji_ends_at(index: int) -> bool:  # an emoji, or an emoji with its one selector
        if emoji_at(index):
            return True
        return 0 <= index < len(text) and text[index] in _VARIATION_SELECTORS and emoji_at(index - 1)

    kept = []
    for index, char in enumerate(text):
        if char == _SOFT_HYPHEN:
            continue
        if char in _VARIATION_SELECTORS and emoji_at(index - 1):
            continue
        if char == _ZWJ and emoji_ends_at(index - 1) and emoji_at(index + 1):
            continue
        kept.append(char)
    return "".join(kept)


def _joined(text: str) -> tuple[str, set[str]]:
    """Steps 1 to 3 above: the text with words joined again, and the character rules matched."""
    found = set()
    composed = _without_benign_invisibles(unicodedata.normalize("NFKC", text))
    visible = "".join(c for c in composed if not is_hidden(c))
    if len(visible) != len(composed):
        found.add("hidden_characters")
    kept, after_letter = [], False
    for char in visible:
        category = unicodedata.category(char)
        if category == "Lm" or category.startswith("M"):
            # a run of modifier letters and marks that started right after a letter
            after_letter = after_letter or bool(kept) and unicodedata.category(kept[-1]) in _BASE_LETTERS
            continue
        if after_letter and category in _BASE_LETTERS:
            found.add("modifier_in_word")
        after_letter = False
        kept.append(char)
    return "".join(kept), found


def _folded(joined: str) -> str:
    """Step 4: accents taken off, look-alike letters of other scripts made Latin."""
    bare = "".join(c for c in unicodedata.normalize("NFD", joined) if not unicodedata.category(c).startswith("M"))
    return unicodedata.normalize("NFC", bare).translate(_LOOK_ALIKES)


def normalize(text: str) -> str:
    """The screening copy the wording rules read (steps 1 to 4 above)."""
    return _folded(_joined(text)[0])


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


def _mixes_scripts(joined: str) -> bool:
    """A word whose base letters come from more than one script, whichever scripts they are.
    Reads the copy after step 3, so hidden characters, modifier letters and marks are gone
    and cannot split a word in two; digits and punctuation are not letters."""
    for word in re.findall(r"[^\W\d_]+", joined):
        scripts = {_script(c) for c in word if unicodedata.category(c) in _BASE_LETTERS}
        if scripts and not set.intersection(*(_WRITTEN_TOGETHER.get(name, {name}) for name in scripts)):
            return True
    return False


# Allow-lists, not lists of known tricks: a Latin letter inside a word must be an ASCII letter,
# with or without accents (its NFD form starts with an ASCII letter: e, n, u under é, ñ, ü),
# whether or not the word has an ASCII letter too; and next to an ASCII letter no letter of
# another script may stand. Script g, dotless i, l with stroke, small capitals, a word made
# only of them, and Cyrillic or Greek letters in a Latin word are flagged whatever block they
# come from. Between two letters or
# digits only these may stand, besides a space and the ASCII underscore.
_JOINERS_ALLOWED = frozenset("-'.,/:&+@#\u2019\u2010")


def _plain_latin(letter: str) -> bool:
    first = unicodedata.normalize("NFD", letter)[0]
    return first.isascii() and first.isalpha()


def _is_word_char(char: str) -> bool:
    return char == "_" or unicodedata.category(char)[0] in "LN"


def _lookalike_in_word(joined: str) -> bool:
    """In a word of two or more letters: a Latin letter that is not a plain or accented ASCII
    letter, or, next to an ASCII letter, a letter of any other script. Or a character outside
    _JOINERS_ALLOWED between two letters, digits or underscores."""
    for word in re.findall(r"[^\W\d_]{2,}", joined):
        odd = [c for c in word if not (c.isascii() or _plain_latin(c))]
        # Any Latin letter that is not a plain or accented ASCII one, even in a word made only of
        # them (small capitals, IPA letters); and next to an ASCII letter, any letter at all.
        if any(_script(c) == "LATIN" for c in odd) or (odd and any(c.isascii() for c in word)):
            return True
    for index in range(1, len(joined) - 1):
        char = joined[index]
        if (char not in _JOINERS_ALLOWED and not char.isspace() and not _is_word_char(char)
                and _is_word_char(joined[index - 1]) and _is_word_char(joined[index + 1])):
            return True
    return False


def _rules_matched(paragraph: str) -> list[str]:
    joined, found = _joined(paragraph)
    plain = _folded(joined)
    rules = [name for name, pattern in RULES.items() if pattern.search(plain)]
    rules += [name for name in ("hidden_characters", "modifier_in_word") if name in found]
    if _mixes_scripts(joined):
        rules.append("mixed_script")
    if _lookalike_in_word(joined):
        rules.append("lookalike_in_word")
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
