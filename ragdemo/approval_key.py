"""The approval key, and the run heads kept next to it.

A decision in decisions.jsonl used to be trusted when it named the write's key and the
SHA-256 of its content. Anyone who could write to the run folder could compute both and
approve any write, or set "require_approval" to false in run.json. Now run.json and every
record of decisions.jsonl carry an HMAC-SHA256 made with a key that lives outside the run
folder: by default ~/.ragdemo/approval.key, or the file named by RAGDEMO_APPROVAL_KEY_FILE.
Whoever can read that file can approve; whoever can only write to the run folder cannot.

The key is made by the first run that needs it (every batch run signs its run.json): 32
bytes from os.urandom, in a folder with mode 0700 and a file with mode 0600. It is refused
(exit 2) when the file or its folder is a symlink, is not owned by the user running the
program, can be read or written by group or others, or lies inside the run folder.

Next to the key, in the folder `runs`, every run folder has its head (runhead.py). The same
rules apply to that folder and to every head in it.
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
    """Exit 2: the approval key, or a file kept next to it, is missing or cannot be trusted."""


def key_file() -> Path:
    """Where the key is looked for. Not resolved: a symlink must be seen as one."""
    return Path(os.path.abspath(os.path.expanduser(os.environ.get(KEY_FILE_ENV) or DEFAULT_KEY_FILE)))


def key_id(key: bytes) -> str:
    """A name for the key that reveals nothing about it, stored with everything it signs."""
    return hmac.new(key, b"ragdemo approval key id", hashlib.sha256).hexdigest()[:16]


def load_key(run_folder: Path, create: bool, path: Path | None = None) -> bytes | None:
    """The key at `path` (default: key_file()), after the checks above. None when there is no
    key and `create` is False."""
    path = Path(path) if path is not None else key_file()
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
    check_private(folder, directory=True)
    if not os.path.lexists(path):
        if not create:
            return None
        try:
            return _create(path)
        except FileExistsError:
            pass  # another process made it a moment ago: use that one
    check_private(path, directory=False)
    data = read_private(path, "approval key", KEY_BYTES)
    if len(data) != KEY_BYTES:
        raise ApprovalKeyError(f"the approval key file {path} does not hold a {KEY_BYTES}-byte key")
    return data


def _refuse_inside(path: Path, run_folder: Path) -> None:
    run = run_folder.resolve()
    key = path.parent.resolve() / path.name
    if key == run or run in key.parents:
        raise ApprovalKeyError(f"the approval key {path} lies inside the run folder {run_folder}; anyone who "
                               f"can write there could sign approvals. Set {KEY_FILE_ENV} to a file outside "
                               f"it (the default is {DEFAULT_KEY_FILE})")


def check_private(path: Path, directory: bool, label: str = "approval key") -> None:
    """Refuse a symlink, the wrong kind of file, another owner, or access by group or others."""
    kind = "folder" if directory else "file"
    info = os.lstat(path)
    if stat.S_ISLNK(info.st_mode):
        raise ApprovalKeyError(f"the {label} {kind} {path} is a symlink; use a real {kind}")
    if not (stat.S_ISDIR(info.st_mode) if directory else stat.S_ISREG(info.st_mode)):
        raise ApprovalKeyError(f"the {label} {kind} {path} is not a {kind}")
    _check_owner_and_mode(path, label, kind, info)


def _check_owner_and_mode(path: Path, label: str, kind: str, info: os.stat_result) -> None:
    if info.st_uid != os.getuid():
        raise ApprovalKeyError(f"the {label} {kind} {path} belongs to another user")
    if info.st_mode & 0o077:
        wanted = "700" if kind == "folder" else "600"
        raise ApprovalKeyError(f"the {label} {kind} {path} is open to other users (mode "
                               f"{stat.S_IMODE(info.st_mode):o}); run chmod {wanted} on it")


def read_private(path: Path, label: str, limit: int) -> bytes:
    """Up to `limit` + 1 bytes of a private file (one more than allowed shows it is too long),
    checked again on the file that was opened, in case it was swapped after check_private."""
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode):
            raise ApprovalKeyError(f"the {label} file {path} is not a file")
        _check_owner_and_mode(path, label, "file", info)
        data = b""
        while len(data) <= limit:
            chunk = os.read(fd, limit + 1 - len(data))
            if not chunk:
                break
            data += chunk
        return data
    finally:
        os.close(fd)


def write_private(path: Path, data: bytes) -> None:
    """Replace `path` with `data` in one step: a crash leaves the old content or the new, never
    a mix. The new file is fsynced before it takes the old one's place, and the folder after."""
    scratch = path.with_name(f"{path.name}.writing-{os.getpid()}")
    try:
        fd = os.open(scratch, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW, 0o600)
        try:
            os.fchmod(fd, 0o600)
            _write_all(fd, data)
            os.fsync(fd)
        finally:
            os.close(fd)
        os.replace(scratch, path)
    except BaseException:
        try:
            os.unlink(scratch)
        except OSError:
            pass
        raise
    folder = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(folder)
    finally:
        os.close(folder)


def _write_all(fd: int, data: bytes) -> None:
    view = memoryview(data)
    while view:
        view = view[os.write(fd, view):]


def _create(path: Path) -> bytes:
    """Make the key in one step: it is written and fsynced under a scratch name, then linked
    into place, which fails with FileExistsError if another process made a key first. A full
    disk or a crash leaves no key file, never a short one that every later run would refuse."""
    key = os.urandom(KEY_BYTES)
    scratch = path.with_name(f"{path.name}.writing-{os.getpid()}")
    try:
        fd = os.open(scratch, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW, 0o600)
        try:
            os.fchmod(fd, 0o600)
            _write_all(fd, key)
            os.fsync(fd)
        finally:
            os.close(fd)
        os.link(scratch, path)
    finally:
        try:
            os.unlink(scratch)
        except OSError:
            pass
    return key
