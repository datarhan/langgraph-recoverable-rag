"""Append-only JSONL trace. One line per event; `seq` only ever goes up."""
import json
from pathlib import Path

from ragdemo.jsonl import cut_off, load_jsonl


class MemoryTracer:
    """Keeps events in a list. Used by eval runs and tests."""

    def __init__(self):
        self.rows: list[dict] = []

    def emit(self, event: str, **fields) -> None:
        self.rows.append({"seq": len(self.rows) + 1, "event": event, **fields})

    def names(self) -> list[str]:
        return [row["event"] for row in self.rows]


class FileTracer:
    """Appends to a file and flushes after every line, so a killed process loses nothing
    it had already traced. (Flush, not fsync: this survives a crash, not a power cut.)

    Opening an existing trace continues after its highest `seq`. A last line cut short by
    a crash is removed and its number is skipped, so no `seq` is ever written twice, and
    the removal is itself traced as `trace_repaired`. A damaged line anywhere else raises
    DamagedRun (see ragdemo/jsonl.py). The caller holds the folder lock: one writer."""

    def __init__(self, path: Path, fresh: bool = False):
        self.path = Path(path)
        if fresh:
            self.path.unlink(missing_ok=True)
        rows, torn_bytes = load_jsonl(self.path, required="seq")
        cut_off(self.path, torn_bytes)
        self.seq = max((row["seq"] for row in rows), default=0)
        self._file = open(self.path, "a", encoding="utf-8")
        if torn_bytes:
            self.seq += 1  # the number the torn line may have carried
            self.emit("trace_repaired", dropped_bytes=torn_bytes)

    def emit(self, event: str, **fields) -> None:
        self.seq += 1
        self._file.write(json.dumps({"seq": self.seq, "event": event, **fields}) + "\n")
        self._file.flush()

    def close(self) -> None:
        self._file.close()


def read_trace(path: Path) -> list[dict]:
    """The complete events of a trace. A torn last line is left out, not repaired."""
    return load_jsonl(path, required="seq")[0]
