"""Batch runs: one LangGraph thread per question, checkpointed in SQLite, resumable."""
import hashlib
import json
import sqlite3
import time
from pathlib import Path

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import Command

from ragdemo.budget import Budget, BudgetExceeded
from ragdemo.errors import UsageError
from ragdemo.graph import build_graph
from ragdemo.lock import folder_lock
from ragdemo.modelcall import ModelCallFailed
from ragdemo.pipeline import build_deps
from ragdemo.providers import make_provider
from ragdemo.providers.scripted import ScriptedProvider
from ragdemo.trace import FileTracer, read_trace

EXIT_OK, EXIT_INCOMPLETE, EXIT_USAGE, EXIT_APPROVAL, EXIT_BUDGET = 0, 1, 2, 3, 4


def run_batch(folder: Path, questions: list[dict], *, resume=False, approve=False,
              require_approval=False, crash_after=None, max_steps=None, max_cost=None,
              provider_name="scripted", wrap_provider=None, sleep=time.sleep) -> int:
    """Answer `questions` into `folder`/outbox.jsonl. Returns the process exit code.

    `wrap_provider` lets the fault-injection run put a wrapper around the provider;
    nothing else in this function knows about faults.
    """
    folder = Path(folder)
    if resume and not (folder / "run.json").exists():
        raise UsageError(f"--resume: no run found in {folder}")
    with folder_lock(folder):  # one writer per folder; a second process gets a UsageError
        return _run_locked(folder, questions, resume, approve, require_approval, crash_after,
                           max_steps, max_cost, provider_name, wrap_provider, sleep)


def _run_locked(folder: Path, questions, resume, approve, require_approval, crash_after,
                max_steps, max_cost, provider_name, wrap_provider, sleep) -> int:
    manifest = _load_or_create_manifest(folder, questions, resume, provider_name, require_approval)
    run_id = manifest["run_id"]

    tracer = FileTracer(folder / "trace.jsonl")  # cuts off a torn last line before anything reads it
    done_steps = {e["step"] for e in read_trace(folder / "trace.jsonl") if e["event"] == "step_done"}
    provider = make_provider(manifest["provider"])
    if wrap_provider:
        provider = wrap_provider(provider)
    deps = build_deps(folder, provider, fallback=ScriptedProvider("scripted-fallback"),
                      tracer=tracer, budget=Budget(max_steps, max_cost), sleep=sleep,
                      crash_after=crash_after, run_id=run_id, done_steps=done_steps,
                      require_approval=manifest["require_approval"])

    if resume:
        tracer.emit("run_resume", run_id=run_id)
    else:
        tracer.emit("run_start", run_id=run_id, provider=provider.name, questions=len(questions))

    connection = sqlite3.connect(folder / "checkpoints.sqlite", check_same_thread=False)
    try:
        graph = build_graph(deps, SqliteSaver(connection))
        completed = failed = pending = 0
        for row in questions:
            thread = {"configurable": {"thread_id": f"{run_id}:{row['id']}"}}
            snapshot = graph.get_state(thread)
            if _finished(snapshot):
                completed += 1
                continue
            if snapshot.interrupts and not approve:
                pending += 1  # still waiting; do not run the node again just to pause again
                continue
            try:
                # durability="sync": the checkpoint is on disk before the next node starts.
                graph.invoke(_next_input(snapshot, row, approve), thread, durability="sync")
            except BudgetExceeded as cap:
                tracer.emit("budget_exceeded", kind=cap.kind, limit=cap.limit, used=cap.used)
                return EXIT_BUDGET
            except ModelCallFailed as error:
                tracer.emit("question_failed", qid=row["id"], error=str(error))
                failed += 1
                continue
            paused = graph.get_state(thread).interrupts
            if paused:
                tracer.emit("approval_required", qid=row["id"], step=f"{row['id']}:outbox",
                            key=paused[0].value["key"])
                pending += 1
            else:
                completed += 1
    finally:
        connection.close()

    if pending:
        tracer.emit("run_paused", pending=pending)
        return EXIT_APPROVAL
    tracer.emit("run_done", completed=completed, failed=failed)
    return EXIT_OK if failed == 0 else EXIT_INCOMPLETE


def _finished(snapshot) -> bool:
    return bool(snapshot.values) and not snapshot.next


def _next_input(snapshot, row: dict, approve: bool):
    """What to hand LangGraph: a fresh state, an approval, or None to continue a thread."""
    if snapshot.interrupts and approve:
        return Command(resume="approved")
    if snapshot.values.get("qid"):
        return None  # continue from the last checkpoint
    return {"qid": row["id"], "question": row["question"], "deliver": True}


def _load_or_create_manifest(folder: Path, questions, resume, provider_name, require_approval) -> dict:
    path = folder / "run.json"
    if resume:
        if not path.exists():
            raise UsageError(f"--resume: no run found in {folder}")
        manifest = json.loads(path.read_text(encoding="utf-8"))
        if require_approval and not manifest["require_approval"]:
            # Stricter on resume is allowed and is stored. Looser is not: once a run
            # requires approval, only --approve lets its writes through.
            manifest["require_approval"] = True
            path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        return manifest
    if path.exists():
        raise UsageError(f"{folder} already holds a run; use --resume or another --dir")
    folder.mkdir(parents=True, exist_ok=True)
    # Derived from the inputs, not random: the same batch gets the same keys and the
    # committed fault trace stays identical from run to run.
    digest = hashlib.sha256(json.dumps([provider_name, questions], sort_keys=True).encode())
    manifest = {"run_id": f"run-{digest.hexdigest()[:10]}", "provider": provider_name,
                "require_approval": require_approval}
    path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest
