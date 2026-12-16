"""Text from documents and files must not be able to drive the terminal it is printed on."""
import json
import os
import shutil
import subprocess
import sys

from conftest import REPO, read_jsonl
from ragdemo.text import terminal_safe

ESC, RIGHT_TO_LEFT_OVERRIDE, ZERO_WIDTH_SPACE, BELL = "\x1b", "\u202e", "\u200b", "\x07"


def test_control_and_direction_characters_are_shown_as_escapes():
    hostile = f"ok{ESC}[2J{RIGHT_TO_LEFT_OVERRIDE}evil{ZERO_WIDTH_SPACE}{BELL}\r\nnext\u2028line"
    safe = terminal_safe(hostile)
    assert safe == "ok\\x1b[2J\\u202eevil\\u200b\\x07\\r\\nnext\\u2028line"
    assert safe.isprintable()


def test_ordinary_text_in_any_script_is_left_alone():
    for text in ["The free trial lasts 14 days.", "Prix: 39 € par mois", "счёт-фактура", "請求書"]:
        assert terminal_safe(text) == text


def test_a_hostile_document_cannot_reach_the_terminal_through_an_answer(tmp_path):
    """Every character terminal_safe escapes, other than tab, newline and carriage return, is
    hidden text to the screen as well (one definition, text.is_hidden). The paragraph that
    holds one is flagged, cannot be quoted, and its sentence never reaches the waiting line;
    the escaping stays as the second line of defence."""
    data = tmp_path / "data"
    shutil.copytree(REPO / "data", data)
    page = data / "corpus" / "free-trial.md"
    page.write_text(page.read_text().replace(
        "The free trial lasts 14 days.",
        f"The free trial lasts 14 days{ESC}[2J{BELL}{RIGHT_TO_LEFT_OVERRIDE}."))
    env = {k: v for k, v in os.environ.items() if k != "ANTHROPIC_API_KEY"}
    env.update(RAGDEMO_DATA=str(data), PYTHONDONTWRITEBYTECODE="1")
    proc = subprocess.run([sys.executable, "-m", "ragdemo", "run", "--dir", str(tmp_path / "run"),
                           "--require-approval"], cwd=REPO, env=env, capture_output=True, text=True, timeout=60)
    assert proc.returncode == 3
    waiting = [line for line in proc.stderr.splitlines() if line.startswith("waiting q01")][0]
    assert "14 days" not in waiting
    assert not {ESC, BELL, RIGHT_TO_LEFT_OVERRIDE} & set(proc.stderr)
    trace = read_jsonl(tmp_path / "run" / "trace.jsonl")
    flagged = [r for r in trace if r["event"] == "passage_flagged" and r["qid"] == "q01"]
    assert flagged and all("hidden_characters" in r["rules"] for r in flagged)
    request = [r for r in trace if r["event"] == "approval_required" and r["qid"] == "q01"][0]
    assert ESC not in request["answer"]


def test_waiting_line_shows_the_question_and_a_hostile_question_cannot_pass_for_the_answer(tmp_path):
    data = tmp_path / "data"
    shutil.copytree(REPO / "data", data)
    questions = data / "eval_set.jsonl"
    asked = "How long does the free trial last?"
    hostile = f'{asked}" refused [-] {ESC}[2J{RIGHT_TO_LEFT_OVERRIDE}'
    lines = questions.read_text().splitlines()
    first = json.loads(lines[0])
    assert first["id"] == "q01" and first["question"] == asked
    questions.write_text("\n".join([json.dumps({**first, "question": hostile}), *lines[1:]]) + "\n")
    env = {k: v for k, v in os.environ.items() if k != "ANTHROPIC_API_KEY"}
    env.update(RAGDEMO_DATA=str(data), PYTHONDONTWRITEBYTECODE="1")
    proc = subprocess.run([sys.executable, "-m", "ragdemo", "run", "--dir", str(tmp_path / "run"),
                           "--require-approval"], cwd=REPO, env=env, capture_output=True, text=True, timeout=60)
    assert proc.returncode == 3
    waiting = {line.split()[1]: line for line in proc.stderr.splitlines() if line.startswith("waiting ")}
    # the question is quoted the way JSON quotes a string, so a quote inside it cannot end it early
    assert waiting["q01"].startswith(f'waiting q01 "{asked}\\" refused [-] \\u001b[2J\\u202e" ')
    assert waiting["q02"].startswith('waiting q02 "How much does the Team plan cost per month?" answered [')
    assert ESC not in proc.stderr and RIGHT_TO_LEFT_OVERRIDE not in proc.stderr


def test_error_messages_are_escaped_too(cli, tmp_path):
    proc = cli("ask", "--id", f"q01{ESC}[2J{RIGHT_TO_LEFT_OVERRIDE}")
    assert proc.returncode == 2 and "unknown --id q01\\x1b[2J\\u202e" in proc.stderr
    assert ESC not in proc.stderr and RIGHT_TO_LEFT_OVERRIDE not in proc.stderr
