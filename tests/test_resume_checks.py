"""A resume checks everything it depends on before it changes anything.

Found late, damage cost twice: the questions before the damaged one were delivered first,
and the run that then stopped with exit 5 had already repaired the trace, saved run.json
and rebuilt the index. Now run.json, the three JSONL files and every thread's checkpoint
are read and checked first. A damaged folder stops with exit 5 and every file as it was.
"""
import os
import shutil
import sqlite3
import subprocess
import sys
from contextlib import closing

import ormsgpack

from conftest import REPO, read_jsonl

DAMAGED = 5


def plant_constructor(db, qid, module, name, arg):
    """The review's plant.py: a record in the newest checkpoint of one thread that, loaded by a
    permissive serializer, would call module.name(arg)."""
    with closing(sqlite3.connect(db)) as conn:
        thread, checkpoint_id, blob = conn.execute(
            "select thread_id, checkpoint_id, checkpoint from checkpoints where thread_id like ? "
            "order by checkpoint_id desc limit 1", (f"%:{qid}",)).fetchone()
        checkpoint = ormsgpack.unpackb(blob, ext_hook=lambda code, data: ormsgpack.Ext(code, data))
        checkpoint["channel_values"]["planted"] = ormsgpack.Ext(1, ormsgpack.packb((module, name, [arg])))
        conn.execute("update checkpoints set checkpoint=? where thread_id=? and checkpoint_id=?",
                     (ormsgpack.packb(checkpoint), thread, checkpoint_id))
        conn.commit()


def snapshot(folder):
    """Every file of the run folder, byte for byte, and when index.sqlite was last written.
    checkpoints.sqlite is compared by its rows: opening an SQLite database may fold its
    write-ahead log into the main file without changing a single row."""
    state = {path.name: path.read_bytes() for path in sorted(folder.iterdir())
             if path.is_file() and not path.name.startswith("checkpoints.sqlite")}
    state["index.sqlite written at"] = (folder / "index.sqlite").stat().st_mtime_ns
    with closing(sqlite3.connect(folder / "checkpoints.sqlite")) as db:
        state["checkpoint rows"] = (sorted(db.execute("select * from checkpoints")),
                                    sorted(db.execute("select * from writes")))
    return state


def test_a_tampered_checkpoint_of_a_later_question_stops_the_resume_before_any_write(cli, tmp_path):
    """Reproduction A of the review: before, q01 to q19 were written and decided, then exit 5."""
    folder, marker = tmp_path / "run", tmp_path / "made-by-the-checkpoint"
    assert cli("run", "--dir", folder, "--require-approval").returncode == 3
    plant_constructor(folder / "checkpoints.sqlite", "q20", "os", "mkdir", str(marker))
    before = snapshot(folder)
    proc = cli("run", "--dir", folder, "--resume", "--approve")
    assert proc.returncode == DAMAGED and "os.mkdir" in proc.stderr and "Traceback" not in proc.stderr
    assert not marker.exists()
    assert snapshot(folder) == before  # no row, no decision, no trace line, index not rebuilt
    assert not (folder / "outbox.jsonl").exists()


def test_damage_with_a_torn_trace_and_an_accepted_code_change_changes_nothing(cli, tmp_path):
    """Reproduction B of the review: a damaged outbox line, a torn trace tail and changed code,
    resumed with --accept-code-change. Before, the trace was repaired, code_change_accepted
    traced, run.json rewritten and the index rebuilt, and only then came exit 5."""
    folder = tmp_path / "run"
    assert cli("run", "--dir", folder, "--require-approval").returncode == 3
    assert cli("run", "--dir", folder, "--resume", "--approve", "q01", "q02").returncode == 3
    outbox = folder / "outbox.jsonl"
    first, second = outbox.read_text().splitlines()
    outbox.write_text("{not a record\n" + second + "\n")
    with open(folder / "trace.jsonl", "a") as trace:
        trace.write('{"seq": 999, "event": "step_st')
    code = tmp_path / "code"
    shutil.copytree(REPO / "ragdemo", code / "ragdemo", ignore=shutil.ignore_patterns("__pycache__"))
    with open(code / "ragdemo" / "tools.py", "a") as tools:
        tools.write("\n# changed after the run started\n")
    before = snapshot(folder)
    env = {k: v for k, v in os.environ.items() if k != "ANTHROPIC_API_KEY"}
    env.update(PYTHONPATH=str(code), RAGDEMO_DATA=str(REPO / "data"), PYTHONDONTWRITEBYTECODE="1")
    proc = subprocess.run([sys.executable, "-m", "ragdemo", "run", "--dir", str(folder), "--resume",
                           "--accept-code-change", "--require-approval"], cwd=tmp_path, env=env,
                          capture_output=True, text=True, timeout=60)
    assert proc.returncode == DAMAGED, proc.stderr
    assert "outbox.jsonl line 1" in proc.stderr and "Traceback" not in proc.stderr
    assert snapshot(folder) == before
    names = [row["event"] for row in read_jsonl_lenient(folder / "trace.jsonl")]
    assert "trace_repaired" not in names and "code_change_accepted" not in names


def read_jsonl_lenient(path):
    """The whole lines of a JSONL file whose last line may be torn."""
    return read_jsonl_lines(path.read_text().splitlines()[:-1] if not path.read_text().endswith("\n")
                            else path.read_text().splitlines())


def read_jsonl_lines(lines):
    import json
    return [json.loads(line) for line in lines if line.strip()]


def test_an_edited_decision_stops_the_resume_and_the_torn_trace_is_left_as_it_is(cli, tmp_path):
    folder = tmp_path / "run"
    assert cli("run", "--dir", folder, "--require-approval").returncode == 3
    decisions = folder / "decisions.jsonl"
    decisions.write_text(decisions.read_text().replace('"q03"', '"q04"', 1))
    with open(folder / "trace.jsonl", "a") as trace:
        trace.write('{"seq": 999, "ev')
    before = snapshot(folder)
    proc = cli("run", "--dir", folder, "--resume", "--approve")
    assert proc.returncode == DAMAGED and "does not carry a valid signature" in proc.stderr
    assert snapshot(folder) == before


def test_a_run_json_that_is_not_json_is_damage_without_a_traceback(cli, tmp_path):
    folder = tmp_path / "run"
    assert cli("run", "--dir", folder, "--max-steps", "20").returncode == 4
    (folder / "run.json").write_text('{"run_id": "run-')
    before = snapshot(folder)
    proc = cli("run", "--dir", folder, "--resume")
    assert proc.returncode == DAMAGED and "run.json is not valid JSON" in proc.stderr
    assert "Traceback" not in proc.stderr and snapshot(folder) == before


def test_a_torn_last_line_is_still_repaired_once_the_checks_pass(cli, tmp_path):
    folder = tmp_path / "run"
    assert cli("run", "--dir", folder, "--require-approval").returncode == 3
    with open(folder / "trace.jsonl", "a") as trace:
        trace.write('{"seq": 999, "ev')
    with open(folder / "decisions.jsonl", "a") as decisions:
        decisions.write('{"v": 2, "kind": "deci')
    assert cli("run", "--dir", folder, "--resume", "--approve").returncode == 0
    names = [row["event"] for row in read_jsonl(folder / "trace.jsonl")]
    assert "trace_repaired" in names and names[-1] == "run_done"
    assert len(read_jsonl(folder / "decisions.jsonl")) == 60 and len(read_jsonl(folder / "outbox.jsonl")) == 30
