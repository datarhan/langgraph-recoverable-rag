"""Batch runs: one LangGraph thread per question, checkpointed in SQLite, resumable."""
import json
import time
from datetime import datetime, timezone
from pathlib import Path

from langgraph.types import Command

from ragdemo import manifest
from ragdemo.approval_key import load_key
from ragdemo.budget import Budget, BudgetExceeded
from ragdemo.checkpoints import newest_checkpoint_ns, open_checkpoints
from ragdemo.errors import DamagedRun, UsageError
from ragdemo.decisions import APPROVED, REJECTED, Decisions, payload_hash
from ragdemo.graph import ApprovalMissing, build_graph
from ragdemo.lock import folder_lock
from ragdemo.modelcall import ModelCallFailed
from ragdemo.outbox import idempotency_key
from ragdemo.paths import require_data
from ragdemo.pipeline import build_deps
from ragdemo.providers import make_provider
from ragdemo.providers.scripted import ScriptedProvider
from ragdemo.jsonl import load_jsonl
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
        # Every check first. Nothing in the folder changes until all of them have passed.
        stored, accepted, decisions = _check_before_resume(folder, questions, provider_name, accept_code_change)
        provider = make_provider(stored["provider"])
        if stored["model"] != getattr(provider, "model", None):
            raise UsageError(f"this run was started with model {stored['model']}; the provider is now set "
                             f"to {getattr(provider, 'model', None)}. Restore the setting or start a new run")
        # Stricter on resume is allowed and is stored. Looser is not: once a run
        # requires approval, only an approval lets its writes through.
        stricter = require_approval and not stored["require_approval"]
        stored["require_approval"] = stored["require_approval"] or require_approval
        if stored["require_approval"] or approve or reject:
            # A key that cannot be trusted stops the run before it writes. Not made here: a run
            # that holds signed decisions needs the key that signed them (decisions.py).
            load_key(folder, create=False)
    else:
        provider = make_provider(provider_name or "scripted")
        if require_approval:
            load_key(folder, create=True)  # made now, so a key that cannot be used stops the run first
        stored = manifest.create(folder, questions, provider.name, getattr(provider, "model", None),
                                 require_approval)
        decisions = Decisions(folder / "decisions.jsonl", stored["run_id"])
    run_id = stored["run_id"]

    # From here on files change: the torn last line of the trace is cut off, code_change_accepted
    # is traced, run.json is saved and the index is rebuilt.
    tracer = FileTracer(folder / "trace.jsonl")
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
                      require_approval=stored["require_approval"], decisions=decisions)

    if resume:
        tracer.emit("run_resume", run_id=run_id)
    else:
        tracer.emit("run_start", run_id=run_id, provider=provider.name, questions=len(questions))

    decide, named = _decisions(approve, reject, questions)
    keys = {row["id"]: idempotency_key(run_id, row["id"], "answer") for row in questions}
    with open_checkpoints(folder / "checkpoints.sqlite") as checkpoints:
        graph = build_graph(deps, checkpoints.saver)

        def state_of(qid: str):
            snapshot = graph.get_state({"configurable": {"thread_id": f"{run_id}:{qid}"}})
            checkpoints.refuse_if_tampered(tracer)
            return snapshot

        def waiting(snapshot):
            """(payload shown to the reviewer, decision already recorded for it), or (None, None)."""
            if not snapshot.interrupts:
                return None, None
            payload = snapshot.interrupts[0].value
            return payload, deps.decisions.get(payload["key"], payload_hash(payload))

        def announce(payload):
            """Show a waiting write: the trace event, the waiting line, and only then the signed
            record that it was shown. A process killed in between leaves no record, so the write
            is shown again by the next command; it never counts as shown without being printed."""
            tracer.emit("approval_required", step=f"{payload['qid']}:outbox", **payload)
            report(_waiting_line(payload))
            deps.decisions.record_shown(payload["key"], payload["qid"], payload_hash(payload))

        # A named decision that contradicts an earlier one stops the command before it decides
        # anything. The one exception is handled below: rejecting a row that is already on
        # disk but not yet checkpointed is reported as too late.
        for qid in sorted(named):
            snapshot, delivered = state_of(qid), keys[qid] in deps.outbox.keys
            if _finished(snapshot):
                earlier = APPROVED if snapshot.values.get("written") else REJECTED
                earlier = earlier if stored["require_approval"] else None
            else:
                earlier = waiting(snapshot)[1]
            too_late = decide(qid) == REJECTED and delivered and not _finished(snapshot)
            if earlier and earlier != decide(qid) and not too_late:
                raise UsageError(f"{qid} was {earlier} earlier{' and has been delivered' if delivered else ''}"
                                 "; the first decision is final")

        completed = rejected = failed = pending = 0
        for row in questions:
            qid, key = row["id"], keys[row["id"]]
            thread = {"configurable": {"thread_id": f"{run_id}:{qid}"}}
            snapshot = state_of(qid)
            if _finished(snapshot):
                if qid in named:
                    report(f"{qid} is not waiting for approval; its decision was already made")
                written = snapshot.values.get("written")
                completed, rejected = completed + bool(written), rejected + (not written)
                continue
            wanted = decide(qid)
            payload, recorded = waiting(snapshot)
            try:
                if key in deps.outbox.keys:
                    if wanted == REJECTED:
                        tracer.emit("rejection_too_late", qid=qid, key=key)
                        report(f"{qid} was already delivered before this rejection; the row stays in the outbox")
                elif payload is not None and recorded:
                    if wanted and wanted != recorded:
                        report(f"{qid} was {recorded} earlier and that has not been carried out yet; a plain "
                               "--resume does it. This command's decision does not apply to it")
                        pending += 1
                        continue
                elif payload is not None:
                    sha = payload_hash(payload)
                    if wanted == APPROVED and not deps.decisions.shown_before(key, sha):
                        # Killed at the pause before the waiting line was printed: nobody has seen
                        # this content, so the approval given now cannot be about it.
                        report(f"{qid} is not approved: it had not been shown before this command. It is "
                               "shown now; read it, then approve it with another --resume --approve")
                        wanted = None
                    if wanted is None:
                        announce(payload)  # still waiting; the node is not run again just to pause again
                        pending += 1
                        continue
                    # On disk, bound to the content shown, before the node may act on it.
                    deps.decisions.record(key, qid, wanted, sha)
                    recorded = wanted
                # durability="sync": the checkpoint is on disk before the next node starts.
                graph.invoke(_next_input(snapshot, row, recorded), thread, durability="sync")
                after = state_of(qid)
                if after.interrupts:
                    announce(after.interrupts[0].value)  # everything the write would contain
                    pending += 1
                    continue
            except BudgetExceeded as cap:
                tracer.emit("budget_exceeded", kind=cap.kind, limit=cap.limit, used=cap.used)
                return EXIT_BUDGET
            except (ModelCallFailed, OSError, ApprovalMissing) as error:
                # OSError: an append to the outbox or to decisions.jsonl failed (disk full,
                # permissions). jsonl.append_line has already cut the file back to its
                # previous size, so later appends are safe; if it could not, it raised
                # DamagedRun, which is not caught here and stops the batch. --resume retries.
                tracer.emit("question_failed", qid=qid, error=str(error))
                failed += 1
                continue
            if after.values.get("written"):
                completed += 1
            elif _finished(after):
                rejected += 1  # the thread ended without a write: the write was rejected
            else:
                # invoke returned, yet the thread is neither waiting nor at its end. That is a
                # failure, never a rejection: --resume picks the thread up again.
                tracer.emit("question_failed", qid=qid, error="the thread stopped before its end")
                failed += 1

    if pending:
        tracer.emit("run_paused", pending=pending)
        return EXIT_APPROVAL
    tracer.emit("run_done", completed=completed, rejected=rejected, failed=failed)
    return EXIT_OK if failed == 0 else EXIT_INCOMPLETE


def _check_before_resume(folder: Path, questions, provider_name, accept_code_change):
    """Read and check everything a resume depends on before it changes a byte: the clock,
    run.json, trace.jsonl, outbox.jsonl, decisions.jsonl (every signature) and the
    checkpoint of every thread (no type this program never stores). Damage raises
    DamagedRun (exit 5) while every file is still as it was. A torn last line is not damage
    here; it is cut off once all the checks have passed. Returns (run.json, accepted code
    change or None, the checked decisions)."""
    _refuse_if_clock_is_behind(folder / "checkpoints.sqlite")
    stored, accepted = manifest.load_for_resume(folder, questions, provider_name, accept_code_change)
    load_jsonl(folder / "trace.jsonl", required="seq")
    load_jsonl(folder / "outbox.jsonl", required="key")
    decisions = Decisions(folder / "decisions.jsonl", stored["run_id"])
    path = folder / "checkpoints.sqlite"
    if path.exists():
        with open_checkpoints(path) as checkpoints:
            graph = build_graph(None, checkpoints.saver)
            for row in questions:
                try:
                    graph.get_state({"configurable": {"thread_id": f"{stored['run_id']}:{row['id']}"}})
                except Exception as error:  # a blob the serializer cannot read, a broken table
                    raise DamagedRun(f"{path}: the checkpoint of {row['id']} cannot be read ({error}). "
                                     "Nothing was changed.") from error
                checkpoints.refuse_if_tampered()
    return stored, accepted, decisions


def _refuse_if_clock_is_behind(path: Path) -> None:
    """Stop a resume while the clock reads earlier than the newest checkpoint. Checkpoints
    made now would sort before the ones they follow (see checkpoints.newest_checkpoint_ns),
    so the run would read stale state back and misreport finished questions as unfinished."""
    newest = newest_checkpoint_ns(path)
    now = time.time_ns()
    if newest is not None and now <= newest:
        when = datetime.fromtimestamp(newest / 1e9, timezone.utc).isoformat(timespec="seconds")
        raise UsageError(f"--resume refused: the clock reads {(newest - now) / 1e9:.0f} s earlier than the "
                         f"newest checkpoint of this run ({when}). LangGraph orders checkpoints by the time "
                         "in their ids, so a resume now would continue from stale state. Correct the clock, "
                         "or wait until it has passed that time, then resume")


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
    """One line per waiting write: id, the question, the status, the citations, the answer.
    The question is quoted as a JSON string, so a quote inside it cannot end it early and
    make the rest of the question read as the status and the answer."""
    cited = ", ".join(payload.get("citations", [])) or "-"
    asked = json.dumps(payload.get("question") or "", ensure_ascii=False)
    return (f"waiting {payload['qid']} {asked} {payload.get('status', '?')} [{cited}] "
            f"{payload.get('answer') or '(no answer)'}")


def _finished(snapshot) -> bool:
    """The thread reached its end. LangGraph saves a node's output before the checkpoint
    that follows it; a process killed in between leaves `next` empty while `tasks` still
    lists the node with its saved output. Such a thread is not finished: invoke(None)
    applies the saved output and carries on."""
    return bool(snapshot.values) and not snapshot.next and not snapshot.tasks


def _next_input(snapshot, row: dict, decision: str | None):
    """What to hand LangGraph: a fresh state, a decision for a paused write, or None to
    continue a thread from its last checkpoint."""
    if snapshot.interrupts:
        return Command(resume=decision or "no decision")  # the node ignores it unless it is recorded
    if snapshot.values.get("qid"):
        return None
    return {"qid": row["id"], "question": row["question"], "deliver": True}
