"""Append-only JSONL trace. One line per event, numbered from 1."""
import json
from pathlib import Path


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
    it had already traced. (Flush, not fsync: this survives a crash, not a power cut.)"""

    def __init__(self, path: Path, fresh: bool = False):
        self.path = Path(path)
        if fresh:
            self.path.unlink(missing_ok=True)
        self.seq = len(read_trace(self.path))
        self._file = open(self.path, "a", encoding="utf-8")

    def emit(self, event: str, **fields) -> None:
        self.seq += 1
        self._file.write(json.dumps({"seq": self.seq, "event": event, **fields}) + "\n")
        self._file.flush()


def read_trace(path: Path) -> list[dict]:
    if not Path(path).exists():
        return []
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line]
