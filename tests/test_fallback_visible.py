"""A reply from the fallback provider never passes for one from the run's own provider.

Every outbox row says which provider gave each reply it rests on (`answered_by`), run_done
counts the rows that rest on the fallback, the command prints them, a waiting write shows
it, and --max-fallbacks stops the batch before the fallback answers at all.
"""
import pytest

from conftest import read_jsonl
from ragdemo import runner
from ragdemo.evaluate import load_questions
from ragdemo.faults import FaultyProvider
from ragdemo.paths import EVAL_SET

QUESTIONS = load_questions(EVAL_SET)
OK, USAGE, PAUSED, BUDGET = 0, 2, 3, 4


def run(folder, **kwargs):
    lines = []
    code = runner.run_batch(folder, QUESTIONS, report=lines.append, sleep=lambda s: None, **kwargs)
    return code, lines


def rows(folder):
    return {row["id"]: row for row in read_jsonl(folder / "outbox.jsonl")}


def test_rows_say_who_answered_and_run_done_counts_the_fallbacks(tmp_path):
    code, lines = run(tmp_path, wrap_provider=FaultyProvider)  # q07 and q19: the answerer falls back
    assert code == OK
    written = rows(tmp_path)
    assert written["q07"]["answered_by"] == {"planner": "scripted", "answerer": "scripted-fallback",
                                             "verifier": "scripted"}
    assert written["q01"]["answered_by"] == {"planner": "scripted", "answerer": "scripted", "verifier": "scripted"}
    fell_back = sorted(q for q, row in written.items() if "scripted-fallback" in row["answered_by"].values())
    assert fell_back == ["q07", "q19"]
    assert read_jsonl(tmp_path / "trace.jsonl")[-1] == {**read_jsonl(tmp_path / "trace.jsonl")[-1],
                                                        "event": "run_done", "completed": 30, "fallbacks": 2}
    assert lines == ["2 of 30 rows in the outbox rest on replies from the fallback provider, not scripted: "
                     "q07 (answerer), q19 (answerer)"]


def test_a_resume_counts_the_fallbacks_of_rows_written_before_it(tmp_path):
    assert run(tmp_path, wrap_provider=FaultyProvider, max_steps=40)[0] == BUDGET  # q07 is done by then
    code, lines = run(tmp_path, resume=True)
    assert code == OK and lines[-1].startswith("1 of 30 rows") and lines[-1].endswith("q07 (answerer)")
    assert read_jsonl(tmp_path / "trace.jsonl")[-1]["fallbacks"] == 1


def test_a_waiting_write_shows_that_the_fallback_answered(tmp_path):
    code, lines = run(tmp_path, wrap_provider=FaultyProvider, require_approval=True)
    assert code == PAUSED
    waiting = {line.split()[1]: line for line in lines if line.startswith("waiting ")}
    assert "(fallback provider: answerer)" in waiting["q07"] and "fallback" not in waiting["q01"]
    shown = [e for e in read_jsonl(tmp_path / "trace.jsonl") if e["event"] == "approval_required" and e["qid"] == "q07"]
    assert shown[0]["answered_by"]["answerer"] == "scripted-fallback"


def test_max_fallbacks_0_stops_before_the_first_fallback_and_resume_continues(tmp_path):
    code, _ = run(tmp_path, wrap_provider=FaultyProvider, max_fallbacks=0)
    assert code == BUDGET
    trace = read_jsonl(tmp_path / "trace.jsonl")
    assert trace[-1]["event"] == "budget_exceeded" and trace[-1]["kind"] == "fallbacks"
    assert "fallback" not in [e["event"] for e in trace]  # the fallback never answered
    assert sorted(rows(tmp_path)) == [f"q0{n}" for n in range(1, 7)]  # stopped at q07
    code, lines = run(tmp_path, resume=True, max_fallbacks=0)  # the provider is back to normal
    assert code == OK and len(rows(tmp_path)) == 30 and lines == []
    assert read_jsonl(tmp_path / "trace.jsonl")[-1]["fallbacks"] == 0


def test_max_fallbacks_must_not_be_negative(cli, tmp_path):
    proc = cli("run", "--dir", tmp_path / "run", "--max-fallbacks", "-1")
    assert proc.returncode == USAGE and "--max-fallbacks" in proc.stderr
    assert not (tmp_path / "run").exists()
