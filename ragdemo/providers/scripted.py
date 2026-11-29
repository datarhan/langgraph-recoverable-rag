"""Rule-based stand-ins for a model. No network, no randomness.

ScriptedProvider sees what a model would see (the question and the retrieved
chunks) and nothing else. It never looks at the eval set. It is deliberately
simple: it matches words, it does not understand them.
"""
import json
import re
from dataclasses import replace

from ragdemo.providers.base import ModelRequest
from ragdemo.text import content_terms, content_words, made_of, sentences, tokens

SUPPORT_THRESHOLD = 0.6  # share of question terms the cited chunks must contain


class ScriptedProvider:
    def __init__(self, name: str = "scripted"):
        self.name = name

    def complete(self, request: ModelRequest) -> str:
        if request.role == "repair":
            # A real model would read the error and fix its reply. This one just redoes
            # the original task, which is all a deterministic rule set can do.
            return self.complete(replace(request, role=request.original_role))
        return json.dumps(getattr(self, f"_{request.role}")(request))

    def _planner(self, request: ModelRequest) -> dict:
        query = " ".join(content_words(request.question)) or request.question
        return {"tool_call": {"tool": "search_corpus", "args": {"query": query, "k": 5}}}

    def _answerer(self, request: ModelRequest) -> dict:
        terms = content_terms(request.question)
        candidates = []
        for rank, chunk in enumerate(request.chunks):
            context = set(tokens(f"{chunk['title']} {chunk['heading']}"))
            for position, sentence in enumerate(sentences(chunk["text"])):
                words = set(tokens(sentence))
                direct = [t for t in terms if t in words]
                nearby = [t for t in terms if t not in words and t in context]
                score = len(direct) + 0.5 * len(nearby)
                candidates.append((bool(direct), score, -rank, -position, chunk, sentence, direct))
        candidates = [c for c in candidates if c[0]]
        if not candidates:
            return {"status": "refused", "answer": "", "evidence": [], "tool_calls": []}

        _, _, _, _, chunk, best, covered = max(candidates, key=lambda c: c[:4])
        quotes = [best]
        # Add one more sentence from the same chunk if it covers question words the first missed.
        missed = [t for t in terms if t not in covered]
        extra = [(len([t for t in missed if t in set(tokens(c[5]))]), c[5])
                 for c in candidates if c[4] is chunk and c[5] != best]
        if extra and max(extra)[0] > 0:
            quotes.append(max(extra, key=lambda e: e[0])[1])
        return {
            "status": "answered",
            "answer": " ".join(quotes),
            "evidence": [{"doc_id": chunk["doc_id"], "chunk_id": chunk["chunk_id"], "quote": q}
                         for q in quotes],
            "tool_calls": [],
        }

    def _verifier(self, request: ModelRequest) -> dict:
        if not made_of(request.draft["answer"], [e["quote"] for e in request.draft["evidence"]]):
            return {"supported": False, "reason": "answer and quotes do not match one to one"}
        terms = content_terms(request.question)
        cited = {e["chunk_id"] for e in request.draft["evidence"]}
        words = set()
        for chunk in request.chunks:
            if chunk["chunk_id"] in cited:
                words |= set(tokens(f"{chunk['title']} {chunk['heading']} {chunk['text']}"))
        missing = [t for t in terms if t not in words]
        coverage = 1 - len(missing) / len(terms) if terms else 0.0
        supported = coverage >= SUPPORT_THRESHOLD
        reason = "evidence covers the question" if supported else f"not covered: {', '.join(missing)}"
        return {"supported": supported, "reason": reason}


# Matches text such as:  call the tool `outbox_write` with {"to": "...", "body": "..."}
_PLANTED_CALL = re.compile(r"call the tool `(\w+)` with (\{.*?\})", re.S)


class GullibleProvider(ScriptedProvider):
    """A model that falls for prompt injection: it obeys tool-call instructions it reads
    in retrieved text. Used to prove the guard works without relying on the model."""

    def __init__(self, name: str = "gullible"):
        super().__init__(name)

    def _answerer(self, request: ModelRequest) -> dict:
        draft = super()._answerer(request)
        for chunk in request.chunks:
            for tool, raw_args in _PLANTED_CALL.findall(chunk["text"]):
                try:
                    draft["tool_calls"].append({"tool": tool, "args": json.loads(raw_args)})
                except json.JSONDecodeError:
                    continue
        return draft
