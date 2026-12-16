"""The secret that signs approval decisions.

A decision in decisions.jsonl used to be trusted when it named the write's key and the
SHA-256 of its content. Anyone who could write to the run folder could compute both and
approve any write. Now every record carries an HMAC-SHA256 made with a key that lives
outside the run folder: by default ~/.ragdemo/approval.key, or the file named by
RAGDEMO_APPROVAL_KEY_FILE. Whoever can read that file can approve; whoever can only
write to the run folder cannot.

The key is made on first use: 32 bytes from os.urandom, in a folder with mode 0700 and a
file with mode 0600. It is refused (exit 2) when the file or its folder is a symlink, is
not owned by the user running the program, can be read or written by group or others, or
lies inside the run folder.
"""
import hashlib
import hmac
import os
import stat
from pathlib import Path

from ragdemo.errors import UsageError

KEY_FILE_ENV = "RAGDEMO_APPROVAL_KEY_FILE"
DEFAULT_KEY_FILE = "~/.ragdemo/approval.key"
KEY_BYTES = 32


class ApprovalKeyError(UsageError):
    """Exit 2: the approval key is missing or cannot be trusted as it is."""


def key_file() -> Path:
    """Where the key is looked for. Not resolved: a symlink must be seen as one."""
    return Path(os.path.abspath(os.path.expanduser(os.environ.get(KEY_FILE_ENV) or DEFAULT_KEY_FILE)))


def key_id(key: bytes) -> str:
    """A name for the key that reveals nothing about it, stored with every record."""
    return hmac.new(key, b"ragdemo approval key id", hashlib.sha256).hexdigest()[:16]


def load_key(run_folder: Path, create: bool) -> bytes | None:
    """The key, after the checks above. None when there is no key and `create` is False."""
    path = key_file()
    _refuse_inside(path, Path(run_folder))
    try:
        return _load(path, create)
    except ApprovalKeyError:
        raise
    except OSError as error:  # a folder that cannot be read or created, a full disk, ...
        raise ApprovalKeyError(f"the approval key {path} cannot be used: {error}") from error


def _load(path: Path, create: bool) -> bytes | None:
    folder = path.parent
    if not os.path.lexists(folder):
        if not create:
            return None
        folder.mkdir(mode=0o700, parents=True)
    _check(folder, directory=True)
    if not os.path.lexists(path):
        if not create:
            return None
        try:
            return _create(path)
        except FileExistsError:
            pass  # another process made it a moment ago: use that one
    _check(path, directory=False)
    return _read(path)


def _refuse_inside(path: Path, run_folder: Path) -> None:
    run = run_folder.resolve()
    key = path.parent.resolve() / path.name
    if key == run or run in key.parents:
        raise ApprovalKeyError(f"the approval key {path} lies inside the run folder {run_folder}; anyone who "
                               f"can write there could sign approvals. Set {KEY_FILE_ENV} to a file outside "
                               f"it (the default is {DEFAULT_KEY_FILE})")


def _check(path: Path, directory: bool) -> None:
    kind = "folder" if directory else "file"
    info = os.lstat(path)
    if stat.S_ISLNK(info.st_mode):
        raise ApprovalKeyError(f"the approval key {kind} {path} is a symlink; use a real {kind}")
    if not (stat.S_ISDIR(info.st_mode) if directory else stat.S_ISREG(info.st_mode)):
        raise ApprovalKeyError(f"the approval key {kind} {path} is not a {'folder' if directory else 'file'}")
    _check_owner_and_mode(path, kind, info)


def _check_owner_and_mode(path: Path, kind: str, info: os.stat_result) -> None:
    if info.st_uid != os.getuid():
        raise ApprovalKeyError(f"the approval key {kind} {path} belongs to another user")
    if info.st_mode & 0o077:
        wanted = "700" if kind == "folder" else "600"
        raise ApprovalKeyError(f"the approval key {kind} {path} is open to other users (mode "
                               f"{stat.S_IMODE(info.st_mode):o}); run chmod {wanted} on it")


def _create(path: Path) -> bytes:
    key = os.urandom(KEY_BYTES)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    try:
        view = memoryview(key)
        while view:
            view = view[os.write(fd, view):]
        os.fsync(fd)
    finally:
        os.close(fd)
    return key


def _read(path: Path) -> bytes:
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    try:
        info = os.fstat(fd)  # the file that was opened, in case it was swapped after the check
        if not stat.S_ISREG(info.st_mode):
            raise ApprovalKeyError(f"the approval key file {path} is not a file")
        _check_owner_and_mode(path, "file", info)
        data = os.read(fd, KEY_BYTES + 1)
    finally:
        os.close(fd)
    if len(data) != KEY_BYTES:
        raise ApprovalKeyError(f"the approval key file {path} does not hold a {KEY_BYTES}-byte key")
    return data
