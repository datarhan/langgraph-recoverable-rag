"""Tokenising shared by the index and the scripted provider. No model, no downloads."""
import re

STOPWORDS = frozenset("""
a an the of to for in on at by from with without and or not no is are was were be been do does did
can could may will would should has have had i me my we our you your it its this that these those
there here what when where which who whom why how many much long often if then than as so any all
each one single get gets got happen happens fennick after before within into out up about per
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
