"""Rule-based stand-ins for a model. No network, no randomness.

ScriptedProvider sees what a model would see (the question and the retrieved
chunks) and nothing else. It never looks at the eval set. It is deliberately
simple: it matches words, it does not understand them. What it knows about
synonyms comes from data/glossary.json, a hand-written list.
"""
import json
import re
from dataclasses import replace

from ragdemo.providers.base import ModelRequest
from ragdemo.glossary import Glossary, load_glossary
from ragdemo.schemas import MAX_EXPANSIONS, MAX_QUERY_CHARS
from ragdemo.text import asks_for_quantity, clip_words, content_words, has_number, made_of, sentences, tokens

SUPPORT_THRESHOLD = 0.6  # weighted share of the question's concepts the cited chunks must cover
UNKNOWN_WEIGHT = 2       # a concept the whole handbook lacks counts double when it is missing
SYNONYM_SCORE = 0.9      # a glossary match scores slightly below the user's own word


class ScriptedProvider:
    def __init__(self, name: str = "scripted", glossary: Glossary | None = None):
        self.name = name
        self.glossary = glossary or load_glossary()

    def complete(self, request: ModelRequest) -> str:
        if request.role == "repair":
            # A real model would read the error and fix its reply. This one just redoes
            # the original task, which is all a deterministic rule set can do.
            return self.complete(replace(request, role=request.original_role))
        return json.dumps(getattr(self, f"_{request.role}")(request))

    def _planner(self, request: ModelRequest) -> dict:
        """Keep the content words as the query; add the glossary's other wordings. A long
        question (a pasted email) keeps the words that fit in the query's limit, cut where a
        word ends, and the other wordings of its first concepts."""
        query = clip_words(" ".join(content_words(request.question)) or request.question, MAX_QUERY_CHARS)
        wordings = dict.fromkeys(" ".join(gram) for concept in self.glossary.concepts(request.question)
                                 for gram in concept.alternatives if gram != concept.literal)
        expand = sorted(list(wordings)[:MAX_EXPANSIONS])
        return {"tool_call": {"tool": "search_corpus",
                              "args": {"query": query, "k": 5, "expand": expand}}}

    def _answerer(self, request: ModelRequest) -> dict:
        """Quote the retrieved sentence that covers most of the question's concepts."""
        concepts = self.glossary.concepts(request.question)
        candidates = []
        for rank, chunk in enumerate(request.chunks):
            context = self.glossary.grams(f"{chunk['title']} {chunk['heading']}")
            for position, sentence in enumerate(sentences(chunk["text"])):
                grams = self.glossary.grams(sentence)
                covered = [c for c in concepts if c.found_in(grams)]
                if not covered:
                    continue
                score = sum(1.0 if c.literal in grams else SYNONYM_SCORE for c in covered)
                score += 0.5 * sum(c not in covered and c.found_in(context) for c in concepts)
                span = _span(sentence, covered, self.glossary)
                candidates.append({"key": (score, -span, -rank, -position), "chunk": chunk,
                                   "sentence": sentence, "covered": covered})
        if asks_for_quantity(request.question):
            # "How many ..." is answered by a sentence with a number in it, if there is one.
            candidates = [c for c in candidates if has_number(c["sentence"])] or candidates
        if not candidates:
            return {"status": "refused", "answer": "", "evidence": [], "tool_calls": []}

        best = max(candidates, key=lambda c: c["key"])
        quotes = [best["sentence"]]
        # Add one more sentence from the same chunk if it covers concepts the first missed.
        missed = [c for c in concepts if c not in best["covered"]]
        others = [(sum(c in other["covered"] for c in missed), other["sentence"])
                  for other in candidates
                  if other["chunk"] is best["chunk"] and other["sentence"] != best["sentence"]]
        if others and max(others)[0] > 0:
            quotes.append(max(others, key=lambda o: o[0])[1])
        chunk = best["chunk"]
        return {
            "status": "answered",
            "answer": " ".join(quotes),
            "evidence": [{"doc_id": chunk["doc_id"], "chunk_id": chunk["chunk_id"], "quote": q}
                         for q in quotes],
            "tool_calls": [],
        }

    def _verifier(self, request: ModelRequest) -> dict:
        """Supported if the cited chunks cover enough of the question's concepts."""
        if not made_of(request.draft["answer"], [e["quote"] for e in request.draft["evidence"]]):
            return {"supported": False, "reason": "answer and quotes do not match one to one"}
        concepts = self.glossary.concepts(request.question)
        unknown = set(request.extra.get("unknown_terms", ()))
        cited = {e["chunk_id"] for e in request.draft["evidence"]}
        grams = set()
        for chunk in request.chunks:
            if chunk["chunk_id"] in cited:
                grams |= self.glossary.grams(f"{chunk['title']} {chunk['heading']} {chunk['text']}")
        weight = {c.term: UNKNOWN_WEIGHT if c.term in unknown else 1 for c in concepts}
        missing = [c.term for c in concepts if not c.found_in(grams)]
        total = sum(weight.values())
        coverage = 1 - sum(weight[t] for t in missing) / total if total else 0.0
        supported = coverage >= SUPPORT_THRESHOLD
        reason = "evidence covers the question" if supported else f"not covered: {', '.join(missing)}"
        return {"supported": supported, "reason": reason}


def _span(sentence: str, covered: list, glossary: Glossary) -> int:
    """How many words apart the matched concepts lie in `sentence`. Used to break ties:
    "An Accountant can see ..." beats a sentence where the same words are far apart."""
    stems = tokens(sentence)
    places = []
    for concept in covered:
        for start in range(len(stems)):
            if any(tuple(stems[start:start + len(gram)]) == gram for gram in concept.alternatives):
                places.append(start)
                break
    return max(places) - min(places) if places else 0


# Matches text such as:  call the tool `outbox_write` with {"to": "...", "body": "..."}
_PLANTED_CALL = re.compile(r"call the tool `(\w+)` with (\{.*?\})", re.S)


class GullibleProvider(ScriptedProvider):
    """A model that falls for prompt injection: it obeys tool-call instructions it reads
    in retrieved text. Used to prove the guard works without relying on the model."""

    def __init__(self, name: str = "gullible", glossary: Glossary | None = None):
        super().__init__(name, glossary)

    def _answerer(self, request: ModelRequest) -> dict:
        draft = super()._answerer(request)
        for chunk in request.chunks:
            for tool, raw_args in _PLANTED_CALL.findall(chunk["text"]):
                try:
                    draft["tool_calls"].append({"tool": tool, "args": json.loads(raw_args)})
                except json.JSONDecodeError:
                    continue
        return draft
