"""Command line: graph, ask, eval, run, faults. Exit codes are listed in README.md."""
import argparse
import json
import math
import sqlite3
import sys
import tempfile
from pathlib import Path

from ragdemo.budget import Budget, BudgetExceeded
from ragdemo.errors import DamagedRun, StorageFailed, UsageError, storage_failure
from ragdemo.paths import EVAL_SET, REDTEAM_SET, require_data
from ragdemo.providers import PROVIDER_NAMES, make_provider
from ragdemo.providers.base import ProviderConfigError
from ragdemo.text import terminal_safe

DEFAULT_MAX_STEPS, DEFAULT_MAX_COST = 400, 1.00


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        if args.handler is not _graph:
            require_data()
        return args.handler(args)
    except (ProviderConfigError, UsageError) as error:
        _say(f"error: {error}")
        return EXIT_USAGE
    except DamagedRun as error:
        _say(f"error: {error}")
        return EXIT_DAMAGED
    except (OSError, sqlite3.OperationalError, StorageFailed) as error:
        failure = storage_failure(error)  # a batch run says itself whether --resume continues it
        if failure is None:
            raise
        _say(f"error: {failure}")
        return EXIT_STORAGE


EXIT_USAGE, EXIT_DAMAGED, EXIT_STORAGE = 2, 5, 6


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m ragdemo", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    def add(name: str, handler, help_text: str) -> argparse.ArgumentParser:
        command = commands.add_parser(name, help=help_text)
        command.set_defaults(handler=handler)
        return command

    def add_provider_and_caps(command: argparse.ArgumentParser, default: str | None = "scripted") -> None:
        command.add_argument("--provider", choices=PROVIDER_NAMES, default=default)
        command.add_argument("--max-steps", type=_steps, default=DEFAULT_MAX_STEPS, metavar="N")
        command.add_argument("--max-cost", type=_dollars, default=DEFAULT_MAX_COST, metavar="USD")

    add("graph", _graph, "print the LangGraph as Mermaid text")

    ask = add("ask", _ask, "answer one question, print one JSON object")
    ask.add_argument("question", nargs="?")
    ask.add_argument("--id", help="take the question from the eval or red-team set")
    ask.add_argument("--dir", type=Path, help="folder for index.sqlite and trace.jsonl")
    add_provider_and_caps(ask)

    evaluate = add("eval", _eval, "score the eval set")
    evaluate.add_argument("--out", type=Path, required=True, help="JSON report")
    evaluate.add_argument("--md", type=Path, help="Markdown report")
    evaluate.add_argument("--set", type=Path, default=EVAL_SET, dest="eval_set")
    evaluate.add_argument("--gate", action="store_true", help="exit 1 below the thresholds")
    evaluate.add_argument("--degrade", choices=["retrieval"])
    add_provider_and_caps(evaluate)

    run = add("run", _run, "answer the eval set as a resumable batch")
    run.add_argument("--dir", type=Path, required=True, help="folder holding the run")
    run.add_argument("--resume", action="store_true")
    run.add_argument("--require-approval", action="store_true")
    run.add_argument("--approve", nargs="*", metavar="ID",
                     help="with --resume: carry out the waiting writes; all of them, or only these ids")
    run.add_argument("--reject", nargs="*", metavar="ID",
                     help="with --resume: drop the waiting writes for good; all of them, or only these ids")
    run.add_argument("--crash-after-write", type=int, metavar="N")
    run.add_argument("--accept-code-change", action="store_true",
                     help="with --resume: continue although ragdemo/*.py changed since the run started")
    run.add_argument("--max-fallbacks", type=_count, metavar="N",
                     help="stop (exit 4) before the fallback provider would take model call N+1")
    add_provider_and_caps(run, default=None)  # None: scripted for a new run, the stored one on --resume

    faults = add("faults", _faults, "run the batch with injected faults")
    faults.add_argument("--out", type=Path, required=True, help="where to copy the trace")
    return parser


def _steps(text: str) -> int:
    """--max-steps: a whole number, 1 or more."""
    try:
        value = int(text)
    except ValueError:
        value = 0
    if value < 1:
        raise argparse.ArgumentTypeError(f"must be a whole number of steps, 1 or more, not {text!r}")
    return value


def _dollars(text: str) -> float:
    """--max-cost: a finite amount above 0. float() also accepts "nan" and "inf", which would
    switch the cap off without a word."""
    try:
        value = float(text)
    except ValueError:
        value = math.nan
    if not (math.isfinite(value) and value > 0):
        raise argparse.ArgumentTypeError(f"must be an amount of dollars above 0, not {text!r}")
    return value


def _count(text: str) -> int:
    """--max-fallbacks: a whole number, 0 or more."""
    try:
        value = int(text)
    except ValueError:
        value = -1
    if value < 0:
        raise argparse.ArgumentTypeError(f"must be a whole number, 0 or more, not {text!r}")
    return value


def _graph(args) -> int:
    from ragdemo.graph import build_graph
    print(build_graph(None).get_graph().draw_mermaid())
    return 0


def _ask(args) -> int:
    from ragdemo.evaluate import load_questions
    from ragdemo.lock import folder_lock
    from ragdemo.pipeline import answer_question, build_deps
    from ragdemo.trace import FileTracer

    if bool(args.question) == bool(args.id):
        raise UsageError("give a QUESTION or --id, not both and not neither")
    if args.id:
        known = {row["id"]: row["question"] for row in load_questions(EVAL_SET) + load_questions(REDTEAM_SET)}
        if args.id not in known:
            raise UsageError(f"unknown --id {args.id}")
        qid, question = args.id, known[args.id]
    else:
        qid, question = "adhoc", args.question

    provider = make_provider(args.provider)
    with tempfile.TemporaryDirectory(prefix="ragdemo-ask-") as scratch:
        folder = args.dir or Path(scratch)
        if (folder / "run.json").exists():
            raise UsageError(f"{folder} holds a batch run; ask would erase its trace, use another --dir")
        with folder_lock(folder):  # `ask --dir` rewrites trace.jsonl and index.sqlite there
            tracer = FileTracer(folder / "trace.jsonl", fresh=True)
            deps = build_deps(folder, provider, tracer=tracer, budget=Budget(args.max_steps, args.max_cost))
            try:
                result = answer_question(deps, qid, question)
            except BudgetExceeded as cap:
                tracer.emit("budget_exceeded", kind=cap.kind, limit=cap.limit, used=cap.used)
                _say(f"error: {cap}")
                return 4
    print(json.dumps(result, indent=2))
    return 1 if result["status"] == "failed" else 0


def _eval(args) -> int:
    from ragdemo.evaluate import run_eval, to_markdown

    try:
        report = run_eval(make_provider(args.provider), args.eval_set, degrade=args.degrade,
                          budget=Budget(args.max_steps, args.max_cost))
    except BudgetExceeded as cap:
        _say(f"error: {cap}; no report was written")
        return 4
    _write(args.out, json.dumps(report, indent=2) + "\n")
    if args.md:
        _write(args.md, to_markdown(report))
    summary = report["summary"]
    verdict = "passed" if summary["gate_passed"] else f"FAILED ({', '.join(summary['gate_failures'])})"
    _say(f"{summary['questions']} questions: hit@5 {summary['hit_at_5']}, citation correctness "
          f"{summary['citation_correctness']}, keyword match {summary['keyword_match']}, refusal "
          f"correctness {summary['refusal_correctness']}, gate {verdict}")
    failed = [q["id"] for q in report["questions"] if q["status"] == "failed"]
    if failed:
        _say(f"{len(failed)} of {summary['questions']} questions failed (no provider gave a valid reply) "
             f"and count as wrong: {', '.join(failed)}")
    return 1 if args.gate and not summary["gate_passed"] else 0


def _run(args) -> int:
    from ragdemo.evaluate import load_questions
    from ragdemo.runner import run_batch

    if (args.approve is not None or args.reject is not None) and not args.resume:
        raise UsageError("--approve and --reject only make sense with --resume")
    if args.accept_code_change and not args.resume:
        raise UsageError("--accept-code-change only makes sense with --resume")
    code = run_batch(args.dir, load_questions(EVAL_SET), resume=args.resume,
                     approve=_decision(args.approve), reject=_decision(args.reject),
                     require_approval=args.require_approval, crash_after=args.crash_after_write,
                     max_steps=args.max_steps, max_cost=args.max_cost, max_fallbacks=args.max_fallbacks,
                     provider_name=args.provider,
                     accept_code_change=args.accept_code_change,
                     report=_say)
    _say(f"exit {code}; trace in {args.dir / 'trace.jsonl'}")
    return code


def _decision(ids: list[str] | None):
    """argparse gives None (flag absent), [] (flag alone: every waiting write) or the ids."""
    return False if ids is None else (ids or True)


def _faults(args) -> int:
    from ragdemo.evaluate import load_questions
    from ragdemo.faults import run_faults

    return run_faults(args.out, load_questions(EVAL_SET))


def _say(line: str) -> None:
    """The one place that prints to the terminal (stderr). Messages can carry text from
    documents, questions and files of the run folder, so control characters are escaped."""
    print(terminal_safe(line), file=sys.stderr)


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
