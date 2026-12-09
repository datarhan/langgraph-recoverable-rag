"""The outbox: a JSONL file where every row carries an idempotency key."""
import hashlib
import os
from pathlib import Path

from ragdemo.jsonl import append_line, cut_off, load_jsonl

CRASH_EXIT_CODE = 70


def idempotency_key(*parts: str) -> str:
    """Same logical write, same key, however many times it is attempted."""
    return hashlib.sha256("|".join(parts).encode()).hexdigest()[:20]


class Outbox:
    def __init__(self, path: Path, tracer, crash_after: int | None = None):
        self.path, self.tracer, self.crash_after = Path(path), tracer, crash_after
        self.appended = 0  # rows appended by this process
        self.keys = self._load_keys()

    def _load_keys(self) -> set[str]:
        """Read the keys already on disk. A last line cut off mid-write is removed (the
        write it belonged to is replayed); a damaged line elsewhere raises DamagedRun."""
        rows, torn_bytes = load_jsonl(self.path, required="key")
        cut_off(self.path, torn_bytes)
        return {row["key"] for row in rows}

    def append(self, key: str, row: dict, qid: str, step: str) -> bool:
        """Append `row` unless `key` is already there. Returns False for a duplicate."""
        if key in self.keys:
            return False
        append_line(self.path, {"key": key, **row})  # fsynced, or rolled back and raised
        self.keys.add(key)
        self.appended += 1
        if self.crash_after == self.appended:
            # The row is on disk; nothing after this line runs. No `write` event, no
            # `step_done`, no checkpoint: exactly the gap an idempotency key is for.
            self.tracer.emit("crash_injected", qid=qid, step=step, after_writes=self.appended)
            os._exit(CRASH_EXIT_CODE)
        return True
