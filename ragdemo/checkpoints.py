"""The SQLite checkpointer, opened so that a checkpoint cannot run code.

LangGraph stores checkpoints as msgpack with extension records that name a Python
callable to rebuild an object: (module, name, arguments). Its default serializer
imports and calls whatever is named. Anyone who can write to checkpoints.sqlite
could then run code in the next `--resume`.

This graph's state is plain JSON (see graph.State), so nothing of ours needs that
feature. The serializer below is built with `allowed_msgpack_modules=None`: only
LangGraph's own fixed list of safe types (its Interrupt and Command records, dates,
UUIDs and the like) is rebuilt, and nothing is added to it. Pickle and the older
JSON constructor format stay off, which is the library default.

Records are read only if they have a type this program writes: msgpack, and null for
an empty value. A record of another type (json, which has its own constructor format,
bytes, pickle) is refused before it is decoded.

A blocked record is also a sign that the file was tampered with, so the run stops
(exit 5) rather than carrying on with whatever else the file now says.

What this does not cover: someone with write access to the run folder can still
edit plain values in a checkpoint, the trace or the outbox. This closes code
execution, not data tampering; that needs file permissions or signed records.
"""
import logging
import sqlite3
import uuid
from contextlib import closing, contextmanager
from pathlib import Path

from langgraph.checkpoint.serde.event_hooks import register_serde_event_listener
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.checkpoint.sqlite import SqliteSaver

from ragdemo.errors import DamagedRun

# The library logs the blocked type's name as it stands in the file. That name is untrusted
# and would reach the terminal raw; this program reports it itself, escaped, so the
# library's warning is turned off.
logging.getLogger("langgraph.checkpoint.serde.jsonplus").setLevel(logging.ERROR)

ALLOWED_MSGPACK_MODULES = None  # None = LangGraph's built-in safe list only, no additions
WRITTEN_TYPES = frozenset({"msgpack", "null"})  # what JsonPlusSerializer.dumps_typed gives for this state


class RecordRefused(Exception):
    """A checkpoint record of a type this program never writes."""


class _StrictSerializer(JsonPlusSerializer):
    def __init__(self, blocked: list[str]):
        super().__init__(pickle_fallback=False, allowed_json_modules=None,
                         allowed_msgpack_modules=ALLOWED_MSGPACK_MODULES)
        self._blocked = blocked

    def loads_typed(self, data):
        if data[0] not in WRITTEN_TYPES:
            described = f"a record of type {str(data[0])[:40]!r}"
            self._blocked.append(described)
            raise RecordRefused(described)
        return super().loads_typed(data)


def strict_serializer(blocked: list[str] | None = None) -> JsonPlusSerializer:
    return _StrictSerializer(blocked if blocked is not None else [])


# 100-ns intervals between the UUID epoch (1582-10-15) and the Unix epoch (1970-01-01).
_UUID_EPOCH_OFFSET = 0x01B21DD213814000


def newest_checkpoint_ns(path: Path) -> int | None:
    """When the newest checkpoint in the file was made, in ns since 1970, read from the ids.

    LangGraph gives every checkpoint a version-6 UUID, which starts with the time it was
    made, and takes the thread's newest checkpoint to be the one with the largest id. So a
    checkpoint made while the clock is behind sorts before the ones it follows, and a later
    read gets the older state back. None if the file has no checkpoints."""
    path = Path(path)
    if not path.exists():
        return None
    try:
        # A plain connection, not a read-only one: after a crash the newest checkpoints may
        # still sit in the write-ahead log, which only a connection that may use it reads.
        with closing(sqlite3.connect(path)) as db:
            ids = [row[0] for row in db.execute("SELECT checkpoint_id FROM checkpoints")]
    except sqlite3.Error:
        return None  # no table yet, or a file the checks that follow will report
    newest = None
    for checkpoint_id in ids:
        try:
            number = uuid.UUID(str(checkpoint_id)).int
        except ValueError:
            continue
        if (number >> 76) & 0xF != 6:
            continue
        stamp = ((number >> 80) << 12) | ((number >> 64) & 0x0FFF)
        made_ns = (stamp - _UUID_EPOCH_OFFSET) * 100
        newest = made_ns if newest is None else max(newest, made_ns)
    return newest


class Checkpoints:
    def __init__(self, path: Path, saver: SqliteSaver, blocked: list[str]):
        self.path, self.saver, self._blocked = path, saver, blocked

    def refuse_if_tampered(self, tracer=None) -> None:
        """Call after anything that reads a checkpoint. The checks before a resume pass no
        tracer: they run before anything may be written, the trace included."""
        if self._blocked:
            if tracer is not None:
                tracer.emit("checkpoint_rejected", type=self._blocked[0])
            raise DamagedRun(f"{self.path} asks to rebuild {self._blocked[0]}, a type this program never "
                             "stores. It was not executed. The file has been altered; the run is "
                             "stopped and nothing further was written.")


@contextmanager
def open_checkpoints(path: Path):
    blocked: list[str] = []

    def on_event(event) -> None:
        if event["kind"] in ("msgpack_blocked", "msgpack_method_blocked"):
            blocked.append(".".join(str(event[k]) for k in ("module", "name", "method") if k in event))

    unregister = register_serde_event_listener(on_event)
    connection = sqlite3.connect(path, check_same_thread=False)
    try:
        yield Checkpoints(Path(path), SqliteSaver(connection, serde=strict_serializer(blocked)), blocked)
    finally:
        connection.close()
        unregister()
