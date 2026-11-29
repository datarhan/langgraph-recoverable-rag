"""Tokenising shared by the index and the scripted provider. No model, no downloads."""
import re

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


_CASED_WORD = re.compile(r"[A-Za-z0-9]+")
PRODUCT_NAME = "Fennick"


def entities(question: str) -> list[str]:
    """Words that look like names: capitalised, and not the first word of a sentence.
    A cheap stand-in for entity recognition; it misses names typed in lower case."""
    found = []
    for sentence in sentences(question):
        for word in _CASED_WORD.findall(sentence)[1:]:
            if word[0].isupper() and word not in ("I", PRODUCT_NAME) and word not in found:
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


def content_terms(text: str) -> list[str]:
    """Stemmed content words of `text`."""
    return [stem(w) for w in content_words(text)]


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


def sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENTENCE_END.split(text.replace("\n", " ")) if s.strip()]
