"""decisions.jsonl: what was shown to the reviewer and what was decided about it. It is the
only authority for a write that needs approval.

Two kinds of line, both signed. When a waiting write has been printed, a "shown" record:

    {"v": 2, "seq": 5, "prev": "<MAC of record 4>", "kind": "shown", "run_id": "run-...",
     "instance": "<32 hex>", "qid": "q05", "key": "<write key>", "payload_sha256": "<hash>",
     "decision": null, "shown_at": "2026-12-16T09:29:00Z", "shown_by": "alice",
     "key_id": "<16 hex>", "mac": "<64 hex>"}

and for each decision a "decision" record, with "decision": "approved" or "rejected" and
"decided_at" and "decided_by" in place of "shown_at" and "shown_by".

`payload_sha256` is the SHA-256 of exactly what the reviewer was shown: qid, key, question,
status, answer, citations and answered_by (every field of the row that would be written). `mac` is an HMAC-SHA256 over every other field of the record
(JSON with sorted keys), made with the approval key, which lives outside the run folder
(approval_key.py). `decided_at` (UTC) and `decided_by` (the OS user) are under the MAC
too. Knowing a write's key and the hash of its content, which the trace shows, is not
enough to approve it: only someone who can read the key file can add a decision that
verifies.

The records form a chain: `seq` counts them from 1 and `prev` is the MAC of the record
before (empty for the first), both under the MAC. A record removed from the middle, or
records moved, break the chain. A record removed from the end leaves a shorter file whose
chain is intact, so the run's head (runhead.py), kept next to the key, records how many
records the run has written and the MAC of the last one.

Why "shown" records. An approval given as `--approve` without ids means "the writes I was
shown". A process killed at the pause, after the write was ready but before it was
printed, would otherwise let that blanket approval cover a write nobody saw. So an
approval is recorded only for content with a "shown" record from an earlier command, and
the runner writes that record only after the waiting line is printed.

Why a file of its own. LangGraph stores the value a paused node was resumed with and hands
it to the node again whenever the node is replayed. If the node fails after an approval
(disk full, process killed), that stored "approved" would still be returned on a later
resume, even one that carries a rejection. So the resume value is not trusted on its own:
the runner records the decision here, fsynced, before it resumes the node, and the node
writes only if this file holds an approval for the very content it is about to write.

Rules, all of them failing closed:
- Every record must verify: version, fields, this run's id and instance, this key, a valid
  MAC, its place in the chain, and the file must end where the head says (or one record
  later, after a crash between the append and the head update). Anything else is damage
  (DamagedRun, exit 5), never an approval, and the run stops.
- Records without a signature, from a version of ragdemo before signing, are not trusted
  and not converted: the run has to start again in another folder (exit 2).
- A decision counts only for the content it was made about. If the answer changes (the
  checkpoints were lost and the question was answered again, or the code changed), the
  old decision does not apply and the write waits for a new one.
- The first decision about a given content is final. A different later one is refused.
- An approval needs a "shown" record for the same content before it. A rejection does not:
  it never releases anything.
"""
import hashlib
import hmac
import json
import os
import pwd
import re
from datetime import datetime, timezone
from pathlib import Path

from ragdemo.approval_key import key_id
from ragdemo.errors import DamagedRun, UsageError
from ragdemo.jsonl import append_line, cut_off, load_jsonl
from ragdemo.runhead import SignedRun

APPROVED, REJECTED = "approved", "rejected"
SHOWN_FIELDS = ("qid", "key", "question", "status", "answer", "citations", "answered_by")
VERSION = 2
_COMMON = frozenset({"v", "seq", "prev", "kind", "run_id", "instance", "qid", "key", "payload_sha256",
                     "decision", "key_id", "mac"})
_FIELDS = {"decision": _COMMON | {"decided_at", "decided_by"}, "shown": _COMMON | {"shown_at", "shown_by"}}
_MAC = re.compile(r"[0-9a-f]{64}")


def payload_hash(payload: dict) -> str:
    """Hash of what the reviewer is shown and the outbox node would write."""
    shown = {field: payload[field] for field in SHOWN_FIELDS}
    return hashlib.sha256(json.dumps(shown, sort_keys=True).encode()).hexdigest()


def sign(key: bytes, record: dict) -> str:
    """The MAC of a record: HMAC-SHA256 over every field but `mac`, as JSON with sorted keys."""
    body = {name: value for name, value in record.items() if name != "mac"}
    return hmac.new(key, b"ragdemo decision record\n" + json.dumps(body, sort_keys=True,
                    separators=(",", ":")).encode(), hashlib.sha256).hexdigest()


def os_user() -> str:
    try:
        return pwd.getpwuid(os.getuid()).pw_name
    except KeyError:  # a uid with no entry in the user database (some containers)
        return f"uid {os.getuid()}"


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class Decisions:
    def __init__(self, path: Path, run: SignedRun | None):
        """Read and check every record. `run` is None outside a batch run (`ask`), where no
        decision is ever needed or recorded."""
        self.path, self.run = Path(path), run
        self._made: dict[tuple[str, str], str] = {}
        self._shown: set[tuple[str, str]] = set()
        self.count, self.last_mac = 0, ""
        # Read only: a resume checks every file before it changes any (runner.py). A decision
        # cut short by a crash was never acted on; repair() removes it once the checks pass.
        rows, self.torn_bytes = load_jsonl(self.path, required="key")
        self._shown_before: frozenset[tuple[str, str]] = frozenset()
        if rows and not any("mac" in row for row in rows):
            raise UsageError(f"{self.path} holds decisions without a signature: it was written by a version "
                             "of ragdemo from before decisions were signed, or by hand. They are not trusted "
                             "and will not be converted. Start the run again in another --dir.")
        if rows and run is None:
            raise UsageError(f"{self.path} holds approval records, which only a batch run reads; "
                             "use another --dir")
        for number, row in enumerate(rows, start=1):
            problem = self._problem(row, number)
            about = (row.get("key"), row.get("payload_sha256"))
            if not problem and row["kind"] == "decision":
                if self._made.get(about, row["decision"]) != row["decision"]:
                    problem = "contradicts an earlier decision about the same content"
                elif row["decision"] == APPROVED and about not in self._shown:
                    problem = "approves content that no earlier record says was shown"
            if problem:
                raise DamagedRun(f"{self.path} record {number} {problem}. It releases nothing and the run "
                                 "is stopped. Nothing was written; repair or remove the file by hand.")
            if row["kind"] == "shown":
                self._shown.add(about)
            else:
                self._made[about] = row["decision"]
            self.count, self.last_mac = number, row["mac"]
        if run is not None:
            run.head.check_decisions(self.count, self.last_mac, rows[-1]["prev"] if rows else "", self.path)
        self._shown_before = frozenset(self._shown)

    def _problem(self, row: dict, number: int) -> str | None:
        """Why a record cannot be trusted, or None."""
        kind = row.get("kind")
        if row.get("v") != VERSION or kind not in _FIELDS or set(row) != _FIELDS[kind]:
            return "is not a signed decision record of this version"
        if any(not isinstance(row[name], str) for name in _FIELDS[kind] - {"v", "seq", "decision"}):
            return "has a field that is not text"
        mine = key_id(self.run.key)
        if row["key_id"] != mine:
            return (f"was signed with another approval key (id {row['key_id']}), not the key at "
                    f"{self.run.key_path} (id {mine})")
        if not _MAC.fullmatch(row["mac"]) or not hmac.compare_digest(row["mac"], sign(self.run.key, row)):
            return "does not carry a valid signature: ragdemo did not write it with this approval key"
        if row["run_id"] != self.run.run_id:
            return f"belongs to another run ({row['run_id']})"
        if row["instance"] != self.run.instance:
            return f"belongs to another run started with the same inputs (instance {row['instance']})"
        if type(row["seq"]) is not int or row["seq"] != number or row["prev"] != self.last_mac:
            return ("is out of place in the chain of records (its number or the record it follows is not "
                    "what the file holds before it): records were removed, added or moved")
        if row["decision"] not in ((APPROVED, REJECTED) if kind == "decision" else (None,)):
            return "holds no valid decision" if kind == "decision" else "is a shown record with a decision"
        return None

    def repair(self) -> None:
        """Cut off a last line that a crash left incomplete."""
        cut_off(self.path, self.torn_bytes)
        self.torn_bytes = 0

    def get(self, key: str, payload_sha256: str) -> str | None:
        """The decision made about this write with exactly this content, if any."""
        return self._made.get((key, payload_sha256))

    def shown_before(self, key: str, payload_sha256: str) -> bool:
        """This content was shown by an earlier command, so an approval given now can be about it."""
        return (key, payload_sha256) in self._shown_before

    def record_shown(self, key: str, qid: str, payload_sha256: str) -> None:
        """Put on disk that this content was shown. Call it after the waiting line is printed."""
        if (key, payload_sha256) in self._shown:
            return
        self._append({"kind": "shown", "qid": qid, "key": key, "payload_sha256": payload_sha256,
                      "decision": None, "shown_at": utc_now(), "shown_by": os_user()})
        self._shown.add((key, payload_sha256))

    def record(self, key: str, qid: str, decision: str, payload_sha256: str) -> None:
        """Put the signed decision on disk. Recording the same decision again is a no-op."""
        if decision not in (APPROVED, REJECTED):
            raise ValueError(f"not a decision: {decision!r}")
        earlier = self._made.get((key, payload_sha256))
        if earlier == decision:
            return
        if earlier is not None:
            raise ValueError(f"{qid} was {earlier} earlier; the first decision is final")
        if decision == APPROVED and (key, payload_sha256) not in self._shown:
            raise ValueError(f"{qid}: this content was never shown, so it cannot be approved")
        self._append({"kind": "decision", "qid": qid, "key": key, "payload_sha256": payload_sha256,
                      "decision": decision, "decided_at": utc_now(), "decided_by": os_user()})
        self._made[(key, payload_sha256)] = decision

    def _append(self, fields: dict) -> None:
        if self.run is None:
            raise RuntimeError("decisions are recorded only in a batch run")
        head = self.run.head
        head.set_decisions(self.count, self.last_mac)  # writes only a head an earlier failure left behind
        row = {"v": VERSION, "seq": self.count + 1, "prev": self.last_mac, "run_id": self.run.run_id,
               "instance": self.run.instance, **fields, "key_id": key_id(self.run.key)}
        row["mac"] = sign(self.run.key, row)
        append_line(self.path, row)  # fsynced, or rolled back and raised
        self.count, self.last_mac = row["seq"], row["mac"]
        head.set_decisions(self.count, self.last_mac)  # killed before this: the head is one record behind
