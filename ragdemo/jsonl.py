"""Reading the append-only JSONL files of a run folder (trace.jsonl, outbox.jsonl).

Both files only ever grow by one `json + "\n"` write at a time, so the one kind of
damage a crash or a power cut can cause is a last line that is cut short. That
line is "torn": the reader reports how many bytes it takes up and the writer
cuts them off. A bad line anywhere else cannot come from a cut-off write. It
means the file was edited or the disk is failing, and the program does not
guess: it raises DamagedRun and leaves the file as it found it.
"""
import errno
import json
import os
from pathlib import Path

from ragdemo.errors import DamagedRun


def load_jsonl(path: Path, required: str | None = None) -> tuple[list[dict], int]:
    """Return (rows, torn_bytes). `required` names a key every row must have."""
    path = Path(path)
    if not path.exists():
        return [], 0
    data = path.read_bytes()
    lines = data.split(b"\n")
    unterminated = lines.pop()  # b"" when the file ends with a newline
    rows, offset = [], 0
    for number, line in enumerate(lines, start=1):
        row = _parse(line, required)
        if row is _BAD:
            if number == len(lines) and not unterminated:
                return rows, len(data) - offset  # a last line that is whole but unreadable
            raise DamagedRun(f"{path} line {number} is not a complete record, and it is not the last "
                             "line, so this is not a write cut short by a crash. Nothing was changed; "
                             "repair or remove the file by hand.")
        if row is not None:
            rows.append(row)
        offset += len(line) + 1
    return rows, len(unterminated)


def cut_off(path: Path, torn_bytes: int) -> None:
    """Remove the torn tail found by load_jsonl. The complete lines are not rewritten."""
    if torn_bytes:
        with open(path, "r+b") as f:
            f.truncate(Path(path).stat().st_size - torn_bytes)


def append_line(path: Path, row: dict, sync: bool = True) -> None:
    """Append one record (and fsync it, unless sync=False), or leave the file exactly as it was.

    If the write fails part-way (disk full, I/O error) the file is cut back to its
    previous size, so a later append cannot land behind half a line, and the OSError is
    raised with the file's name. If even the cut fails the file can no longer be trusted
    and DamagedRun stops the batch.

    The file is written through a bare file descriptor. A buffered file object would keep
    the bytes a full disk refused and try to write them again on truncate and on close,
    so the rollback would fail and the error from close would hide the reason.
    """
    line = (json.dumps(row) + "\n").encode()
    created = not os.path.lexists(path)
    fd = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o666)
    try:
        size = os.fstat(fd).st_size
        try:
            _write_line(fd, line, sync)
        except OSError as error:
            try:
                _roll_back(fd, size, sync)
            except OSError as second:
                raise DamagedRun(f"{path}: a write failed ({error}) and the partial line could not be "
                                 f"removed ({second}). The run is stopped; check the disk, then --resume "
                                 "cuts the torn line off.") from error
            if error.filename is None:
                error.filename = str(path)  # the message then names the file
            raise
    finally:
        try:
            os.close(fd)
        except OSError:
            pass  # the line is fsynced or rolled back by now; an error here must not replace the one above
    if created and sync:
        fsync_folder(Path(path).parent)  # the new file's name is on disk too, not only its line


def fsync_folder(folder: Path) -> None:
    """Make a file created in, or renamed into, `folder` survive a power cut by name."""
    fd = os.open(folder, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _write_line(fd: int, line: bytes, sync: bool) -> None:
    view = memoryview(line)
    while view:  # a write may take only part of the line, most of all on a disk that is nearly full
        written = os.write(fd, view)
        if written <= 0:
            raise OSError(errno.EIO, f"write stored {written} of {len(view)} bytes")
        view = view[written:]
    if sync:
        os.fsync(fd)  # on disk before anyone is told the record exists


def _roll_back(fd: int, size: int, sync: bool) -> None:
    os.ftruncate(fd, size)
    if sync:
        os.fsync(fd)


_BAD = object()


def _parse(line: bytes, required: str | None):
    if not line.strip():
        return None
    try:
        row = json.loads(line)
    except (json.JSONDecodeError, UnicodeDecodeError):
        return _BAD
    if not isinstance(row, dict) or (required and required not in row):
        return _BAD
    return row
