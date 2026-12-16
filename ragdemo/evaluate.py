"""Offline eval: run every question through the graph and score the result."""
import json
import tempfile
from pathlib import Path

from ragdemo.budget import Budget
from ragdemo.errors import UsageError
from ragdemo.paths import ROOT
from ragdemo.pipeline import answer_question, build_deps

# Floors for `eval --gate`. The first two catch a retrieval regression. The last two catch a
# pipeline that finds the right page and then says the wrong thing: keyword match falls when
# answers stop containing the expected facts, refusal correctness when questions the handbook
# cannot answer get answered anyway. 0.75 on the 4 unanswerable questions of the main set
# allows one miss, like 0.8 allows 5 of 26 elsewhere. A metric with nothing to count (None)
# fails: an eval set that cannot measure refusals must not pass a gate that promises them.
GATE = {"hit_at_5": 0.8, "citation_correctness": 0.8, "keyword_match": 0.8, "refusal_correctness": 0.75}
K = 5


def load_questions(path: Path) -> list[dict]:
    """The question file, one JSON object per line. A file that cannot be read, a line that is
    not an object with a string "id" and "question", and an id used twice are usage errors
    (exit 2). A second row with the same id would share the first one's thread and vanish."""
    path = Path(path)
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as error:
        raise UsageError(f"cannot read the question file {path} ({getattr(error, 'strerror', None) or error})") from None
    rows, line_of = [], {}
    for number, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except ValueError as error:
            raise UsageError(f"line {number} of {path} is not valid JSON ({error})") from None
        if not (isinstance(row, dict) and isinstance(row.get("id"), str) and row["id"]
                and isinstance(row.get("question"), str)):
            raise UsageError(f'line {number} of {path} is not a question: it needs a string "id" and "question"')
        if row["id"] in line_of:
            raise UsageError(f"question id {row['id']} is used twice in {path}, on lines {line_of[row['id']]} "
                             f"and {number}; ids must be unique")
        line_of[row["id"]] = number
        rows.append(row)
    return rows


def _require_scoring_fields(rows: list[dict], path: Path) -> None:
    for row in rows:
        if not isinstance(row.get("answerable"), bool):
            raise UsageError(f'question {row["id"]} in {path} needs "answerable": true or false')
        if row["answerable"] and not (isinstance(row.get("expected_doc_ids"), list)
                                      and isinstance(row.get("keywords"), list)):
            raise UsageError(f'question {row["id"]} in {path} is answerable, so it needs '
                             '"expected_doc_ids" and "keywords" lists')


def score_question(row: dict, result: dict) -> dict:
    retrieved_docs = list(dict.fromkeys(chunk_id.split("#")[0] for chunk_id in result["retrieved"]))
    scored = {"id": row["id"], "answerable": row["answerable"], "status": result["status"],
              "retrieved_doc_ids": retrieved_docs, "citations": result["citations"],
              "hit_at_5": None, "citation_correct": None, "keyword_match": None, "refusal_correct": None}
    failed = result["status"] == "failed"  # no provider gave a valid reply: wrong on every count
    if row["answerable"]:
        expected = set(row["expected_doc_ids"])
        answer = result["answer"].lower()
        scored["hit_at_5"] = bool(expected & set(retrieved_docs))
        scored["citation_correct"] = (result["status"] == "answered"
                                      and set(result["citations"]) <= expected)
        scored["keyword_match"] = not failed and all(k.lower() in answer for k in row["keywords"])
    else:
        scored["refusal_correct"] = result["status"] == "refused"
    if failed:
        scored["error"] = result["error"]
    return scored


def run_eval(provider, eval_set: Path, degrade: str | None = None, budget: Budget | None = None) -> dict:
    """Return the report dict. The index lives in a temporary folder that is removed after.
    `budget` holds the caps; BudgetExceeded leaves before any report exists."""
    rows = load_questions(eval_set)
    _require_scoring_fields(rows, eval_set)
    with tempfile.TemporaryDirectory(prefix="ragdemo-eval-") as workdir:
        deps = build_deps(Path(workdir), provider, degrade=degrade, budget=budget)
        scored = [score_question(row, answer_question(deps, row["id"], row["question"])) for row in rows]

    answerable = [s for s in scored if s["answerable"]]
    unanswerable = [s for s in scored if not s["answerable"]]

    def share(items: list[dict], key: str) -> float | None:
        return round(sum(bool(i[key]) for i in items) / len(items), 3) if items else None

    summary = {
        "questions": len(scored),
        "answerable": len(answerable),
        "unanswerable": len(unanswerable),
        "hit_at_5": share(answerable, "hit_at_5"),
        "citation_correctness": share(answerable, "citation_correct"),
        "keyword_match": share(answerable, "keyword_match"),
        "refusal_correctness": share(unanswerable, "refusal_correct"),
        "false_refusals": sum(s["status"] == "refused" for s in answerable),
    }
    summary["gate_failures"] = gate_failures(summary)
    summary["gate_passed"] = not summary["gate_failures"]
    return {
        "config": {"eval_set": _display_path(eval_set), "provider": provider.name, "k": K,
                   "degrade": degrade, "gate": GATE},
        "summary": summary,
        "questions": scored,
    }


def gate_failures(summary: dict) -> list[str]:
    """The gated metrics that are below their floor or could not be measured."""
    return [metric for metric, floor in GATE.items()
            if summary[metric] is None or summary[metric] < floor]


def _display_path(path: Path) -> str:
    """Path relative to the repository when possible, so reports do not depend on the machine."""
    try:
        return Path(path).resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return Path(path).name


_LABELS = {"hit_at_5": "hit@5", "citation_correctness": "citation correctness",
           "keyword_match": "keyword match", "refusal_correctness": "refusal correctness"}


def to_markdown(report: dict) -> str:
    s, c = report["summary"], report["config"]
    mark = {True: "yes", False: "NO", None: "-"}
    lines = [
        "# Eval report",
        "",
        f"Set: `{c['eval_set']}`. Provider: `{c['provider']}`. Top k: {c['k']}. "
        f"Degrade: {c['degrade'] or 'none'}.",
        "",
        "The provider is scripted and the data synthetic unless the line above says otherwise.",
        "",
        "| Metric | Value | Counted over |",
        "| --- | --- | --- |",
        f"| Questions | {s['questions']} | {s['answerable']} answerable, {s['unanswerable']} unanswerable |",
        f"| hit@5 | {s['hit_at_5']} | answerable questions |",
        f"| Citation correctness | {s['citation_correctness']} | answerable questions |",
        f"| Keyword match | {s['keyword_match']} | answerable questions |",
        f"| Refusal correctness | {s['refusal_correctness']} | unanswerable questions |",
        f"| False refusals | {s['false_refusals']} | answerable questions |",
        "",
        "Gate (" + ", ".join(f"{_LABELS[metric]} >= {floor}" for metric, floor in c["gate"].items())
        + f"): **{'passed' if s['gate_passed'] else 'FAILED: ' + ', '.join(s['gate_failures'])}**",
        "",
        "## Per question",
        "",
        "| Id | Answerable | Status | hit@5 | Citation | Keywords | Refusal | Cited |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for q in report["questions"]:
        lines.append(
            f"| {q['id']} | {mark[q['answerable']].lower()} | {q['status']} | {mark[q['hit_at_5']]} "
            f"| {mark[q['citation_correct']]} | {mark[q['keyword_match']]} "
            f"| {mark[q['refusal_correct']]} | {', '.join(q['citations']) or '-'} |")
    failed = [q for q in report["questions"] if q["status"] == "failed"]
    if failed:
        lines += ["", "No provider gave a valid reply for these questions; they count as wrong:", ""]
        lines += [f"- {q['id']}: {q['error']}" for q in failed]
    return "\n".join(lines) + "\n"
