"""Errors the command line turns into an exit code and one line on stderr."""
import sqlite3


class UsageError(Exception):
    """Exit 2: the command cannot do what was asked with this folder or these flags."""


class DamagedRun(Exception):
    """Exit 5: a file of the run folder is damaged in a way the program will not repair."""


class StorageFailed(Exception):
    """Exit 6: a file could not be written or opened: the disk is full, read-only or failing,
    or a folder is not writable. Nothing is left half-written: JSONL appends are cut back,
    SQLite rolls its transaction back, and run.json and the run head are replaced whole.

    `problem` says what failed, `advice` what to do; a batch run gives its own advice."""

    def __init__(self, problem: str,
                 advice: str = "Free some space, or make the folder writable, then run the command again"):
        super().__init__(f"{problem}. {advice}")
        self.problem = problem


# How SQLite names a disk that is full, failing or read-only, or a file it cannot open.
_SQLITE_STORAGE = ("SQLITE_FULL", "SQLITE_IOERR", "SQLITE_CANTOPEN", "SQLITE_READONLY")


def storage_failure(error: BaseException) -> StorageFailed | None:
    """The StorageFailed that `error` stands for, or None when it is not a storage problem."""
    if isinstance(error, StorageFailed):
        return error
    if isinstance(error, sqlite3.OperationalError):
        name = getattr(error, "sqlite_errorname", None) or ""
        if name.startswith(_SQLITE_STORAGE):
            return StorageFailed(f"SQLite could not write or open a database file ({error})")
        return None  # "no such table" and the like are not a disk problem
    if isinstance(error, OSError) and not isinstance(error, (ConnectionError, TimeoutError)):
        return StorageFailed(f"a file could not be written or opened ({error})")
    return None
