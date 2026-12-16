"""decisions.jsonl: the approval decisions of a run. It is the only authority for a write
that needs approval.

One line per decision, signed:

    {"v": 2, "kind": "decision", "run_id": "run-...", "qid": "q05", "key": "<write key>",
     "payload_sha256": "<hash>", "decision": "approved", "decided_at": "2026-12-16T09:30:00Z",
     "decided_by": "alice", "key_id": "<16 hex>", "mac": "<64 hex>"}

`payload_sha256` is the SHA-256 of exactly what the reviewer was shown: qid, key, question,
status, answer and citations. `mac` is an HMAC-SHA256 over every other field of the record
(JSON with sorted keys), made with the approval key, which lives outside the run folder
(approval_key.py). `decided_at` (UTC) and `decided_by` (the OS user) are under the MAC
too. Knowing a write's key and the hash of its content, which the trace shows, is not
enough to approve it: only someone who can read the key file can add a decision that
verifies.

Why a file of its own. LangGraph stores the value a paused node was resumed with and hands
it to the node again whenever the node is replayed. If the node fails after an approval
(disk full, process killed), that stored "approved" would still be returned on a later
resume, even one that carries a rejection. So the resume value is not trusted on its own:
the runner records the decision here, fsynced, before it resumes the node, and the node
writes only if this file holds an approval for the very content it is about to write.

Rules, all of them failing closed:
- Every record must verify: version, fields, this run's id, this key, a valid MAC. One
  that does not is damage (DamagedRun, exit 5), never an approval, and the run stops.
- Records without a signature, from a version of ragdemo before signing, are not trusted
  and not converted: the run has to start again in another folder (exit 2).
- A decision counts only for the content it was made about. If the answer changes (the
  checkpoints were lost and the question was answered again, or the code changed), the
  old decision does not apply and the write waits for a new one.
- The first decision about a given content is final. A different later one is refused.
"""
import hashlib
import hmac
import json
import os
import pwd
import re
from datetime import datetime, timezone
from pathlib import Path

from ragdemo.approval_key import KEY_FILE_ENV, ApprovalKeyError, key_file, key_id, load_key
from ragdemo.errors import DamagedRun, UsageError
from ragdemo.jsonl import append_line, cut_off, load_jsonl

APPROVED, REJECTED = "approved", "rejected"
SHOWN_FIELDS = ("qid", "key", "question", "status", "answer", "citations")
VERSION = 2
_FIELDS = {"decision": frozenset({"v", "kind", "run_id", "qid", "key", "payload_sha256", "decision",
                                  "decided_at", "decided_by", "key_id", "mac"})}
_MAC = re.compile(r"[0-9a-f]{64}")


def payload_hash(payload: dict) -> str:
    """Hash of what the reviewer is shown and the outbox node would write."""
    shown = {field: payload[field] for field in SHOWN_FIELDS}
    return hashlib.sha256(json.dumps(shown, sort_keys=True).encode()).hexdigest()


def sign(key: bytes, record: dict) -> str:
    """The MAC of a record: HMAC-SHA256 over every field but `mac`, as JSON with sorted keys."""
    body = {name: value for name, value in record.items() if name != "mac"}
    return hmac.new(key, json.dumps(body, sort_keys=True, separators=(",", ":")).encode(),
                    hashlib.sha256).hexdigest()


def os_user() -> str:
    try:
        return pwd.getpwuid(os.getuid()).pw_name
    except KeyError:  # a uid with no entry in the user database (some containers)
        return f"uid {os.getuid()}"


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class Decisions:
    def __init__(self, path: Path, run_id: str):
        self.path, self.run_id = Path(path), run_id
        self._key: bytes | None = None
        self._made: dict[tuple[str, str], str] = {}
        rows, torn_bytes = load_jsonl(self.path, required="key")
        cut_off(self.path, torn_bytes)  # a decision cut short was never acted on
        if not rows:
            return
        if not any("mac" in row for row in rows):
            raise UsageError(f"{self.path} holds decisions without a signature: it was written by a version "
                             "of ragdemo from before decisions were signed, or by hand. They are not trusted "
                             "and will not be converted. Start the run again in another --dir.")
        self._key = load_key(self.path.parent, create=False)
        if self._key is None:
            raise ApprovalKeyError(f"{self.path} holds signed decisions, but there is no approval key at "
                                   f"{key_file()}. Set {KEY_FILE_ENV} to the key file this run was "
                                   "approved with.")
        for number, row in enumerate(rows, start=1):
            problem = self._problem(row)
            about = (row.get("key"), row.get("payload_sha256"))
            if not problem and self._made.get(about, row["decision"]) != row["decision"]:
                problem = "contradicts an earlier decision about the same content"
            if problem:
                raise DamagedRun(f"{self.path} record {number} {problem}. It releases nothing and the run "
                                 "is stopped. Nothing was written; repair or remove the file by hand.")
            self._made[about] = row["decision"]

    def _problem(self, row: dict) -> str | None:
        """Why a record cannot be trusted, or None."""
        kind = row.get("kind")
        if row.get("v") != VERSION or kind not in _FIELDS or set(row) != _FIELDS[kind]:
            return "is not a signed decision record of this version"
        if any(not isinstance(value, str) for name, value in row.items() if name != "v"):
            return "has a field that is not text"
        mine = key_id(self._key)
        if row["key_id"] != mine:
            return (f"was signed with another approval key (id {row['key_id']}), not the key at "
                    f"{key_file()} (id {mine})")
        if not _MAC.fullmatch(row["mac"]) or not hmac.compare_digest(row["mac"], sign(self._key, row)):
            return "does not carry a valid signature: ragdemo did not write it with this approval key"
        if row["run_id"] != self.run_id:
            return f"belongs to another run ({row['run_id']})"
        if row["decision"] not in (APPROVED, REJECTED):
            return "holds no valid decision"
        return None

    def get(self, key: str, payload_sha256: str) -> str | None:
        """The decision made about this write with exactly this content, if any."""
        return self._made.get((key, payload_sha256))

    def record(self, key: str, qid: str, decision: str, payload_sha256: str) -> None:
        """Put the signed decision on disk. Recording the same decision again is a no-op."""
        if decision not in (APPROVED, REJECTED):
            raise ValueError(f"not a decision: {decision!r}")
        earlier = self._made.get((key, payload_sha256))
        if earlier == decision:
            return
        if earlier is not None:
            raise ValueError(f"{qid} was {earlier} earlier; the first decision is final")
        if self._key is None:
            self._key = load_key(self.path.parent, create=True)
        row = {"v": VERSION, "kind": "decision", "run_id": self.run_id, "qid": qid, "key": key,
               "payload_sha256": payload_sha256, "decision": decision, "decided_at": utc_now(),
               "decided_by": os_user(), "key_id": key_id(self._key)}
        row["mac"] = sign(self._key, row)
        append_line(self.path, row)
        self._made[(key, payload_sha256)] = decision
