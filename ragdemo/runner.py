"""Batch runs: one LangGraph thread per question, checkpointed in SQLite, resumable."""
import time
from pathlib import Path

from langgraph.types import Command

from ragdemo import manifest
from ragdemo.budget import Budget, BudgetExceeded
from ragdemo.checkpoints import open_checkpoints
from ragdemo.errors import UsageError
from ragdemo.graph import build_graph
from ragdemo.lock import folder_lock
from ragdemo.modelcall import ModelCallFailed
from ragdemo.paths import require_data
from ragdemo.pipeline import build_deps
from ragdemo.providers import make_provider
from ragdemo.providers.scripted import ScriptedProvider
from ragdemo.trace import FileTracer, read_trace

EXIT_OK, EXIT_INCOMPLETE, EXIT_USAGE, EXIT_APPROVAL, EXIT_BUDGET = 0, 1, 2, 3, 4


def run_batch(folder: Path, questions: list[dict], *, resume=False, approve=False,
              require_approval=False, crash_after=None, max_steps=None, max_cost=None,
              provider_name=None, wrap_provider=None, sleep=time.sleep,
              accept_code_change=False) -> int:
    """Answer `questions` into `folder`/outbox.jsonl. Returns the process exit code.

    `wrap_provider` lets the fault-injection run put a wrapper around the provider;
    nothing else in this function knows about faults.
    """
    folder = Path(folder)
    require_data()
    if resume and not (folder / "run.json").exists():
        raise UsageError(f"--resume: no run found in {folder}")
    if not resume and (folder / "run.json").exists():
        raise UsageError(f"{folder} already holds a run; use --resume or another --dir")
    with folder_lock(folder):  # one writer per folder; a second process gets a UsageError
        return _run_locked(folder, questions, resume, approve, require_approval, crash_after,
                           max_steps, max_cost, provider_name, wrap_provider, sleep, accept_code_change)


def _run_locked(folder: Path, questions, resume, approve, require_approval, crash_after,
                max_steps, max_cost, provider_name, wrap_provider, sleep, accept_code_change) -> int:
    accepted = None
    if resume:
        stored, accepted = manifest.load_for_resume(folder, questions, provider_name, accept_code_change)
        provider = make_provider(stored["provider"])
        if stored["model"] != getattr(provider, "model", None):
            raise UsageError(f"this run was started with model {stored['model']}; the provider is now set "
                             f"to {getattr(provider, 'model', None)}. Restore the setting or start a new run")
        # Stricter on resume is allowed and is stored. Looser is not: once a run
        # requires approval, only an approval lets its writes through.
        stricter = require_approval and not stored["require_approval"]
        stored["require_approval"] = stored["require_approval"] or require_approval
    else:
        provider = make_provider(provider_name or "scripted")
        stored = manifest.create(folder, questions, provider.name, getattr(provider, "model", None),
                                 require_approval)
    run_id = stored["run_id"]

    tracer = FileTracer(folder / "trace.jsonl")  # cuts off a torn last line before anything reads it
    if accepted:
        tracer.emit("code_change_accepted", **accepted)
    if resume and (accepted or stricter):
        manifest.save(folder, stored)
    done_steps = {e["step"] for e in read_trace(folder / "trace.jsonl") if e["event"] == "step_done"}
    if wrap_provider:
        provider = wrap_provider(provider)
    deps = build_deps(folder, provider, fallback=ScriptedProvider("scripted-fallback"),
                      tracer=tracer, budget=Budget(max_steps, max_cost), sleep=sleep,
                      crash_after=crash_after, run_id=run_id, done_steps=done_steps,
                      require_approval=stored["require_approval"])

    if resume:
        tracer.emit("run_resume", run_id=run_id)
    else:
        tracer.emit("run_start", run_id=run_id, provider=provider.name, questions=len(questions))

    with open_checkpoints(folder / "checkpoints.sqlite") as checkpoints:
        graph = build_graph(deps, checkpoints.saver)
        completed = failed = pending = 0
        for row in questions:
            thread = {"configurable": {"thread_id": f"{run_id}:{row['id']}"}}
            snapshot = graph.get_state(thread)
            checkpoints.refuse_if_tampered(tracer)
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
