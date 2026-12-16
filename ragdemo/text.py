"""Tokenising shared by the index and the scripted provider. No model, no downloads."""
import re
import unicodedata

# Function words: articles, pronouns, auxiliaries, prepositions, common adverbs, and the words
# that frame a question ("how long", "how quickly"). The product's own name says nothing either.
STOPWORDS = frozenset("""
a an the this that these those there here
i me my mine we us our ours you your yours he him his she her hers it its they them their theirs
somebody someone something anybody anyone anything everybody everyone everything nobody nothing
am is are was were be been being do does did doing done has have had having
can could may might must shall should will would
and or but nor so if then than as because while although though unless until whether
of to for in on at by from with without about into onto out up over under
after before within during between through against across per via
not no yes
what when where which who whom whose why how
many much long often soon quickly fast far
all any both each every either neither some such own same other another
also just only still already yet ever once again too very really quite rather else
please get gets got getting happen happens happened one single
fennick
""".split())

_WORD = re.compile(r"[a-z0-9]+")
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z\"(])")


def stem(word: str) -> str:
    """Very rough suffix stripping so 'refunded', 'refunds' and 'refund' meet."""
    if len(word) > 4 and word.endswith("ies"):
        word = word[:-3] + "y"
    elif len(word) > 4 and word.endswith("ied"):
        word = word[:-3] + "y"
    elif len(word) > 5 and word.endswith("ing"):
        word = word[:-3]
    elif len(word) > 4 and word.endswith("ed"):
        word = word[:-2]
    elif len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
        word = word[:-1]
    if len(word) > 3 and word.endswith("e"):
        word = word[:-1]
    return word


def words(text: str) -> list[str]:
    """Lower-cased words as written."""
    return _WORD.findall(text.lower())


_CASED_WORD = re.compile(r"[^\W_]+")  # letters and digits of any script
PRODUCT_NAME = "Fennick"


# Where a clause begins and a capital letter therefore says nothing: after the end of a
# sentence, a colon or semicolon, an opening bracket or quote, a dash set off by spaces, a
# line break.
_CLAUSE_BREAK = re.compile(r"[.!?:;(\[\"\u201c\u2018]|\s[-\u2013\u2014]\s|\n")
# Words that open a message without being about anything.
GREETINGS = frozenset("hi hello hey dear thanks thank sorry ok okay".split())


def entities(question: str, unknown=()) -> list[str]:
    """Words of `question` that look like names. A cheap stand-in for entity recognition.

    In the middle of a clause a capital letter is the signal: "the Enterprise plan".
    Function words ("Does", "The") and the product's own name never count.

    At the start of a clause every word is capitalised, so the capital proves nothing there.
    Such a word counts as a name only if both hold:
    - the handbook has no word for it (its stem is in `unknown`, the question concepts the
      index does not know under any glossary wording), and it is not a greeting;
    - the next word is not a function word. "Enterprise plan: ..." labels something;
      "Tell me ...", "Explain how ..." open an ordinary sentence.

    Words are read after Unicode normalization (NFKC), in any script: "the Élite plan" and a
    Cyrillic "Е" at the start of "Еnterprise" count. The index reads ASCII words only, so a
    clause-initial word with other letters counts as one the handbook has no word for.

    Misses, by construction: names typed in lower case, and a clause-initial name followed
    by a function word ("Enterprise is how much?").
    """
    unknown = set(unknown)
    found = []
    question = unicodedata.normalize("NFKC", question)
    matches = list(_CASED_WORD.finditer(question))
    for position, match in enumerate(matches):
        word, lower = match.group(), match.group().lower()
        if not word[0].isupper() or lower in STOPWORDS or word in found:
            continue
        starts_clause = position == 0 or bool(
            _CLAUSE_BREAK.search(question[matches[position - 1].end():match.start()]))
        if starts_clause:
            following = matches[position + 1].group().lower() if position + 1 < len(matches) else None
            known = lower.isascii() and stem(lower) not in unknown
            if lower in GREETINGS or known or following in STOPWORDS:
                continue
        found.append(word)
    return found


_QUANTITY_QUESTION = re.compile(r"\bhow (many|much|long|often|soon|quickly|fast)\b|\bnumber of\b"
                                r"|\bwhat (time|percentage|percent)\b")
_NUMBER = re.compile(r"\d|\b(once|twice|one|two|three|four|five|six|seven|eight|nine|ten)\b")


def asks_for_quantity(question: str) -> bool:
    return bool(_QUANTITY_QUESTION.search(question.lower()))


def has_number(sentence: str) -> bool:
    return bool(_NUMBER.search(sentence.lower()))


def tokens(text: str) -> list[str]:
    """Lower-cased, stemmed words, stopwords included."""
    return [stem(w) for w in _WORD.findall(text.lower())]


def content_words(text: str) -> list[str]:
    """Words of `text` that carry meaning, as written, in order, without repeats."""
    seen, kept = set(), []
    for word in _WORD.findall(text.lower()):
        if word not in STOPWORDS and stem(word) not in seen:
            seen.add(stem(word))
            kept.append(word)
    return kept


def clip_words(text: str, limit: int) -> str:
    """At most `limit` characters of `text`, cut where a word ends. Only a first word that is
    longer than `limit` is cut inside, as there is nothing better."""
    if len(text) <= limit:
        return text
    head = text[:limit]
    if not text[limit].isspace():  # the cut falls inside a word: leave that word out
        last_gap = re.search(r"\s+\S*$", head)
        if last_gap and last_gap.start() > 0:
            head = head[:last_gap.start()]
    return head.rstrip() or head


def unused_quotes(answer: str, quotes: list[str]) -> list[str] | None:
    """None if `answer` holds anything besides `quotes` joined by spaces (or is empty);
    otherwise the quotes the answer does not use."""
    rest, used = answer.strip(), set()
    if not rest:
        return None
    while rest:
        match = next((q for q in quotes if q and rest.startswith(q)), None)
        if match is None:
            return None
        used.add(match)
        rest = rest[len(match):].lstrip()
    return [q for q in quotes if q not in used]


def made_of(answer: str, quotes: list[str]) -> bool:
    """True if `answer` is exactly `quotes`, each used, in any order, and nothing else."""
    return unused_quotes(answer, quotes) == []


def sentence_spans(text: str) -> list[tuple[int, int, str]]:
    """Each sentence of `text` with where it lies: (start, end, sentence), `end` exclusive.
    A line break does not end a sentence, so a sentence can run across a paragraph break."""
    flat = text.replace("\n", " ")  # same length, so the offsets hold for `text` too
    cuts = [(m.start(), m.end()) for m in _SENTENCE_END.finditer(flat)]
    starts = [0] + [end for _, end in cuts]
    ends = [start for start, _ in cuts] + [len(flat)]
    return [(start, end, flat[start:end].strip()) for start, end in zip(starts, ends)
            if flat[start:end].strip()]


def sentences(text: str) -> list[str]:
    return [sentence for _, _, sentence in sentence_spans(text)]


# What counts as hidden text. One definition for the screen over retrieved text (screen.py,
# which flags a paragraph holding any of these and strips them before its wording rules
# run) and for the terminal (terminal_safe below, which prints them as escapes), so the two
# cannot drift apart. Control characters (ESC, BEL, NEL, ...), format characters (direction
# overrides, zero-width spaces and joiners, soft hyphen, tags), surrogates, private-use and
# unassigned code points, line and paragraph separators, and the default-ignorable code
# points of other categories. Tab, newline and carriage return are layout, not hidden text.
HIDDEN_CATEGORIES = frozenset({"Cc", "Cf", "Cs", "Co", "Cn", "Zl", "Zp"})
LAYOUT_CONTROLS = frozenset("\t\n\r")
# Default-ignorable code points outside those categories (Unicode DerivedCoreProperties):
# combining grapheme joiner, Hangul fillers, Khmer inherent vowels, Mongolian free variation
# selectors, variation selectors, and the rest of the tag and variation-selector block.
_DEFAULT_IGNORABLE = ((0x034F, 0x034F), (0x115F, 0x1160), (0x17B4, 0x17B5), (0x180B, 0x180F),
                      (0x3164, 0x3164), (0xFE00, 0xFE0F), (0xFFA0, 0xFFA0), (0xE0000, 0xE0FFF))


def is_hidden(char: str) -> bool:
    """True for a character that has no visible form of its own (see above)."""
    if char in LAYOUT_CONTROLS:
        return False
    code = ord(char)
    return (unicodedata.category(char) in HIDDEN_CATEGORIES
            or any(low <= code <= high for low, high in _DEFAULT_IGNORABLE))


_SHORT_ESCAPES = {"\n": "\\n", "\r": "\\r", "\t": "\\t"}


def terminal_safe(text: str) -> str:
    """`text` with every character that could steer a terminal shown as an escape instead.

    Answers, citations and error details come from documents and files, which are not
    trusted. Printed raw, an ESC sequence could clear the screen or rewrite earlier lines,
    and a direction override could make an approval prompt read differently from what
    would be written. Letters of any script are left alone.
    """
    out = []
    for char in text:
        if char in _SHORT_ESCAPES:
            out.append(_SHORT_ESCAPES[char])
        elif is_hidden(char):
            code = ord(char)
            out.append(f"\\x{code:02x}" if code < 0x100 else
                       f"\\u{code:04x}" if code < 0x10000 else f"\\U{code:08x}")
        else:
            out.append(char)
    return "".join(out)
