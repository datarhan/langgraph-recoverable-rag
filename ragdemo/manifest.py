"""run.json: what a batch run was started with, and the check made on --resume.

A resumed run reuses checkpoints: plans, retrieved chunks and drafts computed
earlier. If the handbook, the questions, the glossary or the code changed in
between, the finished part and the rest would come from different inputs and
the outbox would silently mix them. So the inputs are hashed when the run starts
and compared when it is resumed.

- corpus, questions, glossary: no override. Changed data means a new run in a
  new folder.
- code: `--resume --accept-code-change` continues, records the new hash and
  traces `code_change_accepted`. This exists for one case: a bug stopped the
  batch, the bug was fixed, and the rest should run on the fixed code.
- provider and model: stored with the run. A different `--provider` on resume
  is refused; none given means the stored one.
"""
import hashlib
import json
import os
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import ragdemo
from ragdemo.errors import DamagedRun, UsageError
from ragdemo.paths import CORPUS_DIR, GLOSSARY

DATA_INPUTS = ("corpus", "questions", "glossary")
RUN_FILES = ("decisions.jsonl", "outbox.jsonl", "checkpoints.sqlite")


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
    try:
        langgraph = version("langgraph")
    except PackageNotFoundError:
        langgraph = "unknown"
    return {"ragdemo": ragdemo.__version__, "langgraph": langgraph}


def create(folder: Path, questions: list[dict], provider_name: str, model: str | None,
           require_approval: bool) -> dict:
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
    # committed fault trace stays identical from run to run.
    digest = hashlib.sha256(json.dumps([provider_name, questions], sort_keys=True).encode())
    stored = {"run_id": f"run-{digest.hexdigest()[:10]}", "provider": provider_name, "model": model,
              "require_approval": require_approval, "inputs": input_hashes(questions),
              "versions": _versions()}
    save(folder, stored)
    return stored


def load_for_resume(folder: Path, questions: list[dict], provider_name: str | None,
                    accept_code_change: bool) -> tuple[dict, dict | None]:
    """Return (stored manifest, accepted code change or None). Raises UsageError on a mismatch.
    Writes nothing: the caller saves the manifest once it holds the trace."""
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
    if "inputs" not in stored:
        raise UsageError(f"{path} does not record its inputs (it was written by an older version), so "
                         "--resume cannot check them; start a new run in another --dir")
    if provider_name is not None and provider_name != stored["provider"]:
        raise UsageError(f"this run was started with --provider {stored['provider']}; --provider "
                         f"{provider_name} on --resume is refused. Leave the flag out, or start a new run")
    now = input_hashes(questions)
    changed = [name for name in DATA_INPUTS if now[name] != stored["inputs"][name]]
    if changed:
        raise UsageError(f"--resume refused: {', '.join(changed)} changed since this run started. Its "
                         "finished answers came from the old data; start a new run in another --dir")
    accepted = None
    if now["code"] != stored["inputs"]["code"]:
        if not accept_code_change:
            raise UsageError("--resume refused: code changed since this run started (ragdemo/*.py). To "
                             "finish the run on the current code, add --accept-code-change")
        accepted = {"was": stored["inputs"]["code"][:12], "now": now["code"][:12]}
        stored["inputs"]["code"], stored["versions"] = now["code"], _versions()
    return stored, accepted


def save(folder: Path, stored: dict) -> None:
    """Write run.json in one step, so a crash cannot leave half a file."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    scratch = folder / f"run.json.writing-{os.getpid()}"
    scratch.write_text(json.dumps(stored, indent=2) + "\n", encoding="utf-8")
    os.replace(scratch, folder / "run.json")
