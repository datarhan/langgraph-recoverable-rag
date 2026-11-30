"""Batch runs: one LangGraph thread per question, checkpointed in SQLite, resumable."""
import time
from pathlib import Path

from langgraph.types import Command

from ragdemo import manifest
from ragdemo.budget import Budget, BudgetExceeded
from ragdemo.checkpoints import open_checkpoints
from ragdemo.errors import UsageError
from ragdemo.graph import APPROVED, REJECTED, build_graph
from ragdemo.lock import folder_lock
from ragdemo.modelcall import ModelCallFailed
from ragdemo.paths import require_data
from ragdemo.pipeline import build_deps
from ragdemo.providers import make_provider
from ragdemo.providers.scripted import ScriptedProvider
from ragdemo.trace import FileTracer, read_trace

EXIT_OK, EXIT_INCOMPLETE, EXIT_USAGE, EXIT_APPROVAL, EXIT_BUDGET = 0, 1, 2, 3, 4


def run_batch(folder: Path, questions: list[dict], *, resume=False, approve=False, reject=False,
              require_approval=False, crash_after=None, max_steps=None, max_cost=None,
              provider_name=None, wrap_provider=None, sleep=time.sleep,
              accept_code_change=False, report=lambda line: None) -> int:
    """Answer `questions` into `folder`/outbox.jsonl. Returns the process exit code.

    `approve` and `reject` are False, True (every waiting write) or a collection of question
    ids. `report` receives one line of text per write that is waiting for a decision.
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
        return _run_locked(folder, questions, resume, approve, reject, require_approval, crash_after,
                           max_steps, max_cost, provider_name, wrap_provider, sleep, accept_code_change,
                           report)


def _run_locked(folder: Path, questions, resume, approve, reject, require_approval, crash_after,
                max_steps, max_cost, provider_name, wrap_provider, sleep, accept_code_change,
                report) -> int:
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

    decide, named = _decisions(approve, reject, questions)
    with open_checkpoints(folder / "checkpoints.sqlite") as checkpoints:
        graph = build_graph(deps, checkpoints.saver)
        completed = rejected = failed = pending = 0
        for row in questions:
            qid = row["id"]
            thread = {"configurable": {"thread_id": f"{run_id}:{qid}"}}
            snapshot = graph.get_state(thread)
            checkpoints.refuse_if_tampered(tracer)
            if _finished(snapshot):
                if qid in named:
                    report(f"{qid} is not waiting for approval; its decision was already made")
                written = snapshot.values.get("written")
                completed, rejected = completed + bool(written), rejected + (not written)
                continue
            decision = decide(qid) if snapshot.interrupts else None
            if snapshot.interrupts and decision is None:
                pending += 1  # still waiting; do not run the node again just to pause again
                report(_waiting_line(snapshot.interrupts[0].value))
                continue
            try:
                # durability="sync": the checkpoint is on disk before the next node starts.
                graph.invoke(_next_input(snapshot, row, decision), thread, durability="sync")
            except BudgetExceeded as cap:
                tracer.emit("budget_exceeded", kind=cap.kind, limit=cap.limit, used=cap.used)
                return EXIT_BUDGET
            except ModelCallFailed as error:
                tracer.emit("question_failed", qid=qid, error=str(error))
                failed += 1
                continue
            after = graph.get_state(thread)
            checkpoints.refuse_if_tampered(tracer)
            if after.interrupts:
                # Everything the write would contain, so the decision is about the content.
                tracer.emit("approval_required", step=f"{qid}:outbox", **after.interrupts[0].value)
                report(_waiting_line(after.interrupts[0].value))
                pending += 1
            elif after.values.get("written"):
                completed += 1
            else:
                rejected += 1

    if pending:
        tracer.emit("run_paused", pending=pending)
        return EXIT_APPROVAL
    tracer.emit("run_done", completed=completed, rejected=rejected, failed=failed)
    return EXIT_OK if failed == 0 else EXIT_INCOMPLETE


def _decisions(approve, reject, questions):
    """Turn --approve / --reject into a function qid -> APPROVED, REJECTED or None (no decision).
    Each is False (not given), True (every waiting write) or a collection of question ids."""
    if approve is True and reject is True:
        raise UsageError("--approve and --reject without ids both mean every waiting write; give ids")
    approve_ids = set() if isinstance(approve, bool) else set(approve)
    reject_ids = set() if isinstance(reject, bool) else set(reject)
    unknown = sorted((approve_ids | reject_ids) - {row["id"] for row in questions})
    if unknown:
        raise UsageError(f"not a question id of this run: {', '.join(unknown)}")
    if approve_ids & reject_ids:
        raise UsageError(f"both approved and rejected: {', '.join(sorted(approve_ids & reject_ids))}")

    def decide(qid: str) -> str | None:
        if qid in approve_ids:
            return APPROVED
        if qid in reject_ids:
            return REJECTED
        return APPROVED if approve is True else REJECTED if reject is True else None

    return decide, approve_ids | reject_ids


def _waiting_line(payload: dict) -> str:
    cited = ", ".join(payload.get("citations", [])) or "-"
    return (f"waiting {payload['qid']} {payload.get('status', '?')} [{cited}] "
            f"{payload.get('answer') or '(no answer)'}")


def _finished(snapshot) -> bool:
    return bool(snapshot.values) and not snapshot.next


def _next_input(snapshot, row: dict, decision: str | None):
    """What to hand LangGraph: a fresh state, a decision for a paused write, or None to
    continue a thread from its last checkpoint."""
    if snapshot.interrupts:
        return Command(resume=decision)
    if snapshot.values.get("qid"):
        return None
    return {"qid": row["id"], "question": row["question"], "deliver": True}
