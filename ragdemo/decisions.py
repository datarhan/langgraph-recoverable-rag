"""decisions.jsonl: the approval decisions of a run, one line per write, first one final.

Why a file of its own. LangGraph stores the value a paused node was resumed with and
hands it to the node again whenever the node is replayed. If the node fails after an
approval (the disk is full, the process is killed), that stored "approved" would still be
returned on a later resume, even one that carries a rejection. So the outbox node does not
take its decision from the resume value alone: the runner records the decision here,
fsynced, before it resumes the node, and the node writes only if the record says so.

The first recorded decision for a key is final. A later, different decision is refused by
the runner; it is never silently replaced.
"""
import json
import os
from pathlib import Path

from ragdemo.jsonl import cut_off, load_jsonl

APPROVED, REJECTED = "approved", "rejected"


class Decisions:
    def __init__(self, path: Path):
        self.path = Path(path)
        rows, torn_bytes = load_jsonl(self.path, required="key")
        cut_off(self.path, torn_bytes)  # a decision cut short was never acted on
        self._by_key = {row["key"]: row["decision"] for row in rows}

    def get(self, key: str) -> str | None:
        return self._by_key.get(key)

    def record(self, key: str, qid: str, decision: str) -> None:
        """Put the decision on disk. Recording the same decision again is a no-op."""
        if decision not in (APPROVED, REJECTED):
            raise ValueError(f"not a decision: {decision!r}")
        if self._by_key.get(key, decision) != decision:
            raise ValueError(f"{qid} was {self._by_key[key]} earlier; the first decision is final")
        if key in self._by_key:
            return
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps({"key": key, "qid": qid, "decision": decision}) + "\n")
            f.flush()
            os.fsync(f.fileno())
        self._by_key[key] = decision
