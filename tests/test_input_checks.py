"""Bad input and bad arguments end with a documented exit code and one line, not a traceback.

A question file that cannot be read, holds a line that is not JSON or uses an id twice, a
--dir that is a file, a folder where the lock file should be, and caps that would switch
themselves off (--max-cost nan) are usage errors: exit 2, and nothing is written. eval has
the same step and cost caps as ask and run.
"""
import json
import re

import pytest

from conftest import REPO

USAGE, BUDGET = 2, 4


def one_line(proc):
    lines = proc.stderr.strip().splitlines()
    assert "Traceback" not in proc.stderr and len(lines) == 1, proc.stderr
    return lines[0]


def questions_file(tmp_path, *lines):
    path = tmp_path / "questions.jsonl"
    path.write_text("\n".join(lines) + "\n")
    return path


def test_a_lock_name_taken_by_a_folder_is_a_usage_error(cli, tmp_path):
    (tmp_path / "run" / ".lock").mkdir(parents=True)
    proc = cli("run", "--dir", tmp_path / "run")
    assert proc.returncode == USAGE
    assert one_line(proc).endswith(".lock is a folder, but ragdemo keeps its lock file under that name. "
                                   "Remove it, or use another --dir")
    assert sorted(p.name for p in (tmp_path / "run").iterdir()) == [".lock"]


@pytest.mark.parametrize("command", [["run"], ["ask", "How long does the free trial last?"]])
def test_a_dir_that_is_a_file_is_a_usage_error(cli, tmp_path, command):
    (tmp_path / "file").write_text("not a folder")
    proc = cli(*command, "--dir", tmp_path / "file")
    assert proc.returncode == USAGE and "is not a folder: a file is in the way" in one_line(proc)


@pytest.mark.parametrize("lines, message", [
    (['{"id": "x1", "question": "a", "answerable": false}', '{bad'], "line 2 of .* is not valid JSON"),
    (['["x1", "a"]'], 'line 1 of .* is not a question: it needs a string "id" and "question"'),
    (['{"id": "x1", "question": "a", "answerable": false}', '{"id": "x1", "question": "b", "answerable": false}'],
     "question id x1 is used twice in .*, on lines 1 and 2; ids must be unique"),
    (['{"id": "x1", "question": "a"}'], 'question x1 in .* needs "answerable": true or false'),
    (['{"id": "x1", "question": "a", "answerable": true}'],
     'question x1 in .* is answerable, so it needs "expected_doc_ids" and "keywords" lists'),
], ids=["not-json", "not-an-object", "duplicate-id", "no-answerable", "no-expected-docs"])
def test_a_bad_question_file_is_a_usage_error(cli, tmp_path, lines, message):
    proc = cli("eval", "--set", questions_file(tmp_path, *lines), "--out", tmp_path / "eval.json")
    assert proc.returncode == USAGE
    assert re.search(message, one_line(proc))
    assert not (tmp_path / "eval.json").exists()


def test_a_missing_question_file_is_a_usage_error(cli, tmp_path):
    proc = cli("eval", "--set", tmp_path / "missing.jsonl", "--out", tmp_path / "eval.json")
    assert proc.returncode == USAGE and "cannot read the question file" in one_line(proc)


def test_a_duplicate_id_in_the_batch_questions_stops_run_before_anything_is_written(tmp_path):
    import os
    import shutil
    import subprocess
    import sys

    data = tmp_path / "data"
    shutil.copytree(REPO / "data", data)
    questions = data / "eval_set.jsonl"
    rows = questions.read_text().splitlines()
    second_q05 = json.dumps({**json.loads(rows[4]), "question": "How long does the free trial last?"})
    questions.write_text("\n".join([*rows, second_q05]) + "\n")
    env = {k: v for k, v in os.environ.items() if k != "ANTHROPIC_API_KEY"}
    env.update(RAGDEMO_DATA=str(data), PYTHONDONTWRITEBYTECODE="1")
    proc = subprocess.run([sys.executable, "-m", "ragdemo", "run", "--dir", str(tmp_path / "run")], cwd=REPO,
                          env=env, capture_output=True, text=True, timeout=60)
    assert proc.returncode == USAGE and "question id q05 is used twice" in one_line(proc)
    assert not (tmp_path / "run").exists()


@pytest.mark.parametrize("flag, value", [("--max-cost", "nan"), ("--max-cost", "inf"), ("--max-cost", "-1"),
                                         ("--max-cost", "0"), ("--max-steps", "0"), ("--max-steps", "-5"),
                                         ("--max-fallbacks", "-1"), ("--max-steps", "ten")])
def test_a_cap_that_would_switch_itself_off_is_refused(cli, tmp_path, flag, value):
    proc = cli("run", "--dir", tmp_path / "run", flag, value)
    assert proc.returncode == USAGE and f"argument {flag}: must be" in proc.stderr
    assert not (tmp_path / "run").exists()


@pytest.mark.parametrize("command", [["ask", "How long does the free trial last?"], ["eval", "--out", "OUT"]])
def test_nan_is_refused_by_ask_and_eval_too(cli, tmp_path, command):
    proc = cli(*[str(tmp_path / "eval.json") if part == "OUT" else part for part in command], "--max-cost", "nan")
    assert proc.returncode == USAGE and "argument --max-cost: must be" in proc.stderr


def test_eval_has_a_cost_cap_and_writes_no_report_when_it_is_hit(cli, tmp_path):
    proc = cli("eval", "--out", tmp_path / "eval.json", "--max-cost", "0.01")
    assert proc.returncode == BUDGET
    assert one_line(proc).startswith("error: cost cap reached") and "no report was written" in proc.stderr
    assert not (tmp_path / "eval.json").exists()


def test_eval_has_a_step_cap(cli, tmp_path):
    proc = cli("eval", "--out", tmp_path / "eval.json", "--max-steps", "8")
    assert proc.returncode == BUDGET and one_line(proc).startswith("error: steps cap reached: used 8, limit 8")
