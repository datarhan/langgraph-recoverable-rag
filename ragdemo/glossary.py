"""Everyday words for handbook words, from data/glossary.json.

A question is read as a list of concepts. A concept is one content word or one
glossary phrase of the question, together with every other way the glossary
knows to say it. A text covers a concept if any of those ways occurs in it.
Everything is compared after stemming.
"""
import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from ragdemo.paths import DATA_DIR
from ragdemo.text import STOPWORDS, stem, tokens, words

Gram = tuple[str, ...]


@dataclass(frozen=True)
class Concept:
    term: str                        # as the question said it, stemmed: "money back"
    alternatives: frozenset[Gram]    # includes the term itself

    @property
    def literal(self) -> Gram:
        return tuple(self.term.split())

    def found_in(self, grams: set[Gram]) -> bool:
        return not self.alternatives.isdisjoint(grams)


class Glossary:
    def __init__(self, groups: list[list[str]]):
        self._alternatives: dict[Gram, set[Gram]] = {}
        for group in groups:
            members = {tuple(tokens(entry)) for entry in group}
            for member in members:
                self._alternatives.setdefault(member, set()).update(members)
        self.longest = max((len(gram) for gram in self._alternatives), default=1)

    def concept(self, gram: Gram) -> Concept:
        return Concept(" ".join(gram), frozenset(self._alternatives.get(gram, {gram})))

    def concepts(self, question: str) -> list[Concept]:
        """Concepts of `question` in order, without repeats. Glossary phrases win over
        single words; stopwords that are not part of a phrase are dropped."""
        raw = words(question)
        stems = [stem(w) for w in raw]
        found, position = {}, 0
        while position < len(stems):
            for length in range(min(self.longest, len(stems) - position), 1, -1):
                gram = tuple(stems[position:position + length])
                if gram in self._alternatives:
                    break
            else:
                gram, length = (stems[position],), 1
                if raw[position] in STOPWORDS:
                    position += 1
                    continue
            found.setdefault(gram, self.concept(gram))
            position += length
        return list(found.values())

    def grams(self, text: str) -> set[Gram]:
        """Every run of 1..longest stemmed words in `text`, for Concept.found_in."""
        stems = tokens(text)
        return {tuple(stems[i:i + n]) for n in range(1, self.longest + 1)
                for i in range(len(stems) - n + 1)}


@lru_cache(maxsize=None)
def load_glossary(path: Path = DATA_DIR / "glossary.json") -> Glossary:
    return Glossary(json.loads(Path(path).read_text(encoding="utf-8"))["groups"])
