"""decisions.jsonl: the approval decisions of a run. It is the only authority for a write
that needs approval.

One line per decision: the write's idempotency key, a SHA-256 of exactly what the reviewer
was shown (question, status, answer, citations), and "approved" or "rejected".

Why a file of its own. LangGraph stores the value a paused node was resumed with and hands
it to the node again whenever the node is replayed. If the node fails after an approval
(disk full, process killed), that stored "approved" would still be returned on a later
resume, even one that carries a rejection. So the resume value is not trusted on its own:
the runner records the decision here, fsynced, before it resumes the node, and the node
writes only if this file holds an approval for the very content it is about to write.

Rules, all of them failing closed:
- A decision counts only for the content it was made about. If the answer changes (the
  checkpoints were lost and the question was answered again, or the code changed), the
  old decision does not apply and the write waits for a new one.
- The first decision about a given content is final. A different later one is refused.
- A line that is not exactly one of the two decisions is damage (DamagedRun), never an
  approval.
"""
import hashlib
import json
from pathlib import Path

from ragdemo.errors import DamagedRun
from ragdemo.jsonl import append_line, cut_off, load_jsonl

APPROVED, REJECTED = "approved", "rejected"
SHOWN_FIELDS = ("qid", "key", "question", "status", "answer", "citations")


def payload_hash(payload: dict) -> str:
    """Hash of what the reviewer is shown and the outbox node would write."""
    shown = {field: payload[field] for field in SHOWN_FIELDS}
    return hashlib.sha256(json.dumps(shown, sort_keys=True).encode()).hexdigest()


class Decisions:
    def __init__(self, path: Path):
        self.path = Path(path)
        rows, torn_bytes = load_jsonl(self.path, required="key")
        cut_off(self.path, torn_bytes)  # a decision cut short was never acted on
        self._made: dict[tuple[str, str], str] = {}
        for number, row in enumerate(rows, start=1):
            about, decision = (row["key"], row.get("payload_sha256")), row.get("decision")
            if (decision not in (APPROVED, REJECTED) or not isinstance(about[1], str)
                    or self._made.get(about, decision) != decision):
                raise DamagedRun(f"{self.path} record {number} is not a valid decision, or contradicts an "
                                 "earlier one. Nothing was written; repair or remove the file by hand.")
            self._made[about] = decision

    def get(self, key: str, payload_sha256: str) -> str | None:
        """The decision made about this write with exactly this content, if any."""
        return self._made.get((key, payload_sha256))

    def record(self, key: str, qid: str, decision: str, payload_sha256: str) -> None:
        """Put the decision on disk. Recording the same decision again is a no-op."""
        if decision not in (APPROVED, REJECTED):
            raise ValueError(f"not a decision: {decision!r}")
        earlier = self._made.get((key, payload_sha256))
        if earlier == decision:
            return
        if earlier is not None:
            raise ValueError(f"{qid} was {earlier} earlier; the first decision is final")
        append_line(self.path, {"key": key, "qid": qid, "payload_sha256": payload_sha256,
                                "decision": decision})
        self._made[(key, payload_sha256)] = decision
