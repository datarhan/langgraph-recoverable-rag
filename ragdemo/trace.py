"""Append-only JSONL trace. One line per event; `seq` only ever goes up."""
from pathlib import Path

from ragdemo.jsonl import append_line, cut_off, load_jsonl


class MemoryTracer:
    """Keeps events in a list. Used by eval runs and tests."""

    def __init__(self):
        self.rows: list[dict] = []

    def emit(self, event: str, **fields) -> None:
        self.rows.append({"seq": len(self.rows) + 1, "event": event, **fields})

    def names(self) -> list[str]:
        return [row["event"] for row in self.rows]


class FileTracer:
    """Appends every event with one unbuffered write, so a killed process loses nothing it
    had already traced. (Not fsynced: this survives a crash, not a power cut.) A write that
    fails part-way, on a full disk, is cut back and raises OSError, so the trace never holds
    half a line in front of a whole one (see ragdemo/jsonl.append_line).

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
        if torn_bytes:
            self.seq += 1  # the number the torn line may have carried
            self.emit("trace_repaired", dropped_bytes=torn_bytes)

    def emit(self, event: str, **fields) -> None:
        self.seq += 1  # taken even if the write fails, so a number is never used twice
        append_line(self.path, {"seq": self.seq, "event": event, **fields}, sync=False)


def read_trace(path: Path) -> list[dict]:
    """The complete events of a trace. A torn last line is left out, not repaired."""
    return load_jsonl(path, required="seq")[0]
