"""One writer per folder.

Every command that writes into `--dir` holds an exclusive advisory lock on
`<dir>/.lock` for as long as it runs. The lock belongs to the open file, so the
kernel drops it when the process ends, however it ends: a normal exit, an
exception, `os._exit`, or SIGKILL. Nothing has to be cleaned up and a stale
lock cannot exist. It uses `fcntl.flock`, so it works on Linux and macOS and on
local disks; it is not a lock across machines on a network share.
"""
import fcntl
from contextlib import contextmanager
from pathlib import Path

from ragdemo.errors import UsageError

LOCK_NAME = ".lock"


class FolderBusy(UsageError):
    pass


@contextmanager
def folder_lock(folder: Path):
    """Hold the lock on `folder`, or raise FolderBusy at once if another process has it."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    with open(folder / LOCK_NAME, "a+") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise FolderBusy(f"{folder} is in use by another ragdemo process (it holds "
                             f"{folder / LOCK_NAME}); wait for it to finish or use another --dir") from None
        yield
