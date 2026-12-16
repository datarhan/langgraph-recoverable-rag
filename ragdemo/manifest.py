"""run.json: what a batch run was started with, and the check made on --resume.

A resumed run reuses checkpoints: plans, retrieved chunks and drafts computed
earlier. If the handbook, the questions, the glossary or the code changed in
between, the finished part and the rest would come from different inputs and
the outbox would silently mix them. So the inputs are hashed when the run starts
and compared when it is resumed.

- corpus, questions, glossary: no override. Changed data means a new run in a
  new folder.
- code, and the versions of langgraph, langgraph-checkpoint and
  langgraph-checkpoint-sqlite (a new version can read the stored checkpoints
  differently): `--resume --accept-code-change` continues, records the new hash
  and versions and traces `code_change_accepted`. This exists for one case: a
  bug stopped the batch, the bug was fixed, and the rest should run on the fixed
  code.
- provider and model: stored with the run. A different `--provider` on resume
  is refused; none given means the stored one.
- require_approval: fixed when the run starts. `--require-approval` on the resume
  of a run started without it is refused: rows may already have gone out
  unapproved. Start a new run with the flag instead.

run.json is signed: `mac` is an HMAC-SHA256 over the rest of the file (JSON with
sorted keys), made with the approval key (approval_key.py). Someone who can write
to the run folder but cannot read the key cannot set require_approval to false, or
change anything else, without the resume refusing the file (exit 5). A run.json
without a signature, written before runs were signed, is not resumed (exit 2).
Each saved version names the one before it in `previous_mac`, and the run's head,
next to the key, names the version saved last, so an older signed copy put back
is refused as well (runhead.py).
"""
import hashlib
import hmac
import json
import os
import re
import secrets
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import ragdemo
from ragdemo.approval_key import KEY_FILE_ENV, ApprovalKeyError, key_id
from ragdemo.errors import DamagedRun, UsageError
from ragdemo.jsonl import fsync_folder
from ragdemo.paths import CORPUS_DIR, GLOSSARY
from ragdemo.runhead import RunHead, SignedRun, has_head

DATA_INPUTS = ("corpus", "questions", "glossary")
LIBRARIES = ("langgraph", "langgraph-checkpoint", "langgraph-checkpoint-sqlite")
RUN_FILES = ("decisions.jsonl", "outbox.jsonl", "checkpoints.sqlite")
FIELDS = frozenset({"run_id", "instance", "provider", "model", "require_approval", "inputs", "versions",
                    "key_id", "previous_mac", "mac"})
_MAC = re.compile(r"[0-9a-f]{64}")


def sign(key: bytes, stored: dict) -> str:
    """HMAC-SHA256 over every field but `mac`, as JSON with sorted keys."""
    body = {name: value for name, value in stored.items() if name != "mac"}
    return hmac.new(key, b"ragdemo run.json\n" + json.dumps(body, sort_keys=True, separators=(",", ":")).encode(),
                    hashlib.sha256).hexdigest()


def _digest(parts) -> str:
    digest = hashlib.sha256()
    for part in parts:
        data = part if isinstance(part, bytes) else str(part).encode()
        digest.update(len(data).to_bytes(8, "big") + data)  # length-prefixed: no ambiguity between parts
    return digest.hexdigest()


def _tree_hash(folder: Path, pattern: str) -> str:
    files = sorted(p for p in Path(folder).rglob(pattern) if "__pycache__" not in p.parts)
    return _digest(part for p in files for part in (p.relative_to(folder).as_posix(), p.read_bytes()))


def code_hash(package: Path | None = None) -> str:
    """Hash of every .py file of the package: the version of the nodes, the graph and the guards."""
    return _tree_hash(package or Path(ragdemo.__file__).resolve().parent, "*.py")


def input_hashes(questions: list[dict]) -> dict:
    return {"corpus": _tree_hash(CORPUS_DIR, "*.md"),
            "questions": _digest([json.dumps(questions, sort_keys=True)]),
            "glossary": _digest([GLOSSARY.read_bytes()]),
            "code": code_hash()}


def _versions() -> dict:
    found = {"ragdemo": ragdemo.__version__}
    for name in LIBRARIES:
        try:
            found[name] = version(name)
        except PackageNotFoundError:
            found[name] = "unknown"
    return found


def create(folder: Path, questions: list[dict], provider_name: str, model: str | None,
           require_approval: bool, key: bytes, key_path: Path) -> tuple[dict, SignedRun]:
    path = Path(folder) / "run.json"
    if path.exists():
        raise UsageError(f"{folder} already holds a run; use --resume or another --dir")
    # Keys and thread ids are derived from the inputs, so rows, decisions or checkpoints left
    # behind by an earlier run would be taken for this run's own. Refuse instead of adopting them.
    leftovers = [name for name in RUN_FILES if (Path(folder) / name).exists()]
    if leftovers:
        raise UsageError(f"{folder} has no run.json but holds files of an earlier run "
                         f"({', '.join(leftovers)}); use an empty --dir")
    # Derived from the inputs, not random: the same batch gets the same keys and the
    # committed fault trace stays identical from run to run. `instance` is random: it tells
    # this run apart from another one started with the same inputs.
    digest = hashlib.sha256(json.dumps([provider_name, questions], sort_keys=True).encode())
    stored = {"run_id": f"run-{digest.hexdigest()[:10]}", "instance": secrets.token_hex(16),
              "provider": provider_name, "model": model, "require_approval": require_approval,
              "inputs": input_hashes(questions), "versions": _versions(), "key_id": key_id(key),
              "previous_mac": None}
    stored["mac"] = sign(key, stored)
    head = RunHead.create(key_path, stored, folder)  # first: a run.json on disk always has its head
    _write(folder, stored)
    return stored, SignedRun(stored["run_id"], stored["instance"], key, Path(key_path), head)


def read(folder: Path) -> dict:
    """run.json as it is on disk, before any check of its signature. Writes nothing."""
    path = Path(folder) / "run.json"
    if not path.exists():
        raise UsageError(f"--resume: no run found in {folder}")
    try:
        stored = json.loads(path.read_bytes())
    except (ValueError, UnicodeDecodeError) as error:
        raise DamagedRun(f"{path} is not valid JSON ({error}). Nothing was changed; repair or remove the "
                         "file by hand, or start a new run in another --dir.") from error
    if not isinstance(stored, dict):
        raise DamagedRun(f"{path} does not hold a run description. Nothing was changed.")
    if "mac" not in stored:
        raise UsageError(f"{path} is not signed: it was written by a version of ragdemo from before runs "
                         "were signed, or by hand. It cannot be checked, so the run is not resumed; start "
                         "a new run in another --dir")
    return stored


def verify(folder: Path, stored: dict, key: bytes, key_path: Path) -> SignedRun:
    """Check the signature of run.json and that it is the version the run's head names.
    Writes nothing; a head one version behind is marked for repair (runhead.py)."""
    path = Path(folder) / "run.json"
    mac = stored["mac"]
    if not isinstance(mac, str) or not _MAC.fullmatch(mac) or not hmac.compare_digest(mac, sign(key, stored)):
        # key_id is under the signature too. It points at another key only when this key has no
        # head for the folder either; with a head here, the run was started with this key and
        # the file was changed.
        if stored.get("key_id") != key_id(key) and not has_head(key_path, folder):
            raise ApprovalKeyError(f"{path} was signed with another approval key (id {stored.get('key_id')}), "
                                   f"not the key at {key_path} (id {key_id(key)}). Set {KEY_FILE_ENV} to the "
                                   "key file this run was started with")
        raise DamagedRun(f"{path} does not carry a valid signature: it was changed after ragdemo wrote it. "
                         "Nothing was changed; start a new run in another --dir.")
    if set(stored) != FIELDS:
        raise DamagedRun(f"{path} is not a run description of this version of ragdemo. Nothing was changed.")
    head = RunHead.load(key_path, stored, path, folder)
    return SignedRun(stored["run_id"], stored["instance"], key, Path(key_path), head)


def check_inputs(stored: dict, questions: list[dict], provider_name: str | None,
                 accept_code_change: bool) -> dict | None:
    """Return the accepted code change or None. Raises UsageError on a mismatch. Writes
    nothing: the caller saves run.json once it holds the trace."""
    if provider_name is not None and provider_name != stored["provider"]:
        raise UsageError(f"this run was started with --provider {stored['provider']}; --provider "
                         f"{provider_name} on --resume is refused. Leave the flag out, or start a new run")
    now = input_hashes(questions)
    changed = [name for name in DATA_INPUTS if now[name] != stored["inputs"][name]]
    if changed:
        raise UsageError(f"--resume refused: {', '.join(changed)} changed since this run started. Its "
                         "finished answers came from the old data; start a new run in another --dir")
    accepted = None
    versions = _versions()
    recorded = stored["versions"] if isinstance(stored.get("versions"), dict) else {}
    libraries = {name: [recorded.get(name, "not recorded"), versions[name]] for name in LIBRARIES
                 if recorded.get(name) != versions[name]}
    if now["code"] != stored["inputs"]["code"] or libraries:
        what = ["code changed since this run started (ragdemo/*.py)"] if now["code"] != stored["inputs"]["code"] else []
        if libraries:
            what.append("library versions changed since this run started ("
                        + ", ".join(f"{name} {was} -> {is_now}" for name, (was, is_now) in libraries.items())
                        + "), and a new version can read the stored checkpoints differently")
        if not accept_code_change:
            raise UsageError(f"--resume refused: {'; '.join(what)}. To finish the run on the current code, "
                             "add --accept-code-change")
        accepted = {"was": stored["inputs"]["code"][:12], "now": now["code"][:12]}
        if libraries:
            accepted["libraries"] = libraries
        stored["inputs"]["code"], stored["versions"] = now["code"], versions
    return accepted


def save(folder: Path, stored: dict, run: SignedRun) -> dict:
    """Sign and write a new version of run.json, then move the head to it. A crash in between
    leaves the head one version behind, which the next resume accepts and repairs."""
    new = {name: value for name, value in stored.items() if name != "mac"}
    new["previous_mac"] = stored["mac"]
    new["mac"] = sign(run.key, new)
    _write(folder, new)
    run.head.set_run_json(new["mac"])
    return new


def _write(folder: Path, stored: dict) -> None:
    """Write run.json in one step, so a crash cannot leave half a file."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    scratch = folder / f"run.json.writing-{os.getpid()}"
    with open(scratch, "w", encoding="utf-8") as out:
        out.write(json.dumps(stored, indent=2) + "\n")
        out.flush()
        os.fsync(out.fileno())
    os.replace(scratch, folder / "run.json")
    fsync_folder(folder)  # the rename is on disk before the head is moved to the new version
