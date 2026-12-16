"""A checkpoint file someone else could write to must not be able to run code.

Threat model: an attacker who can write files in the run folder (a shared volume, a
restored backup, another job on the same host) but cannot change the installed code.
LangGraph's default serializer rebuilds arbitrary Python objects named in the checkpoint,
which would turn that write access into code execution on the next --resume.
"""
import json
import sqlite3

import ormsgpack

from conftest import read_jsonl


def plant_constructor_call(db, module, name, args):
    """Rewrite the newest checkpoint so that loading it would call module.name(*args)."""
    conn = sqlite3.connect(db)
    thread, checkpoint_id, blob = conn.execute(
        "select thread_id, checkpoint_id, checkpoint from checkpoints"
        " order by checkpoint_id desc limit 1").fetchone()
    checkpoint = ormsgpack.unpackb(blob, ext_hook=lambda code, data: ormsgpack.Ext(code, data))
    checkpoint["channel_values"]["planted"] = ormsgpack.Ext(1, ormsgpack.packb((module, name, args)))
    conn.execute("update checkpoints set checkpoint=? where thread_id=? and checkpoint_id=?",
                 (ormsgpack.packb(checkpoint), thread, checkpoint_id))
    conn.commit()
    conn.close()


def test_tampered_checkpoint_does_not_execute_and_the_resume_is_refused(cli, tmp_path):
    run, marker = tmp_path / "run", tmp_path / "created-by-the-checkpoint"
    assert cli("run", "--dir", run, "--max-steps", "10").returncode == 4
    rows_before = len(read_jsonl(run / "outbox.jsonl"))
    trace_before = (run / "trace.jsonl").read_bytes()
    plant_constructor_call(run / "checkpoints.sqlite", "os", "mkdir", [str(marker)])

    proc = cli("run", "--dir", run, "--resume")

    assert not marker.exists()  # the planted os.mkdir() did not run
    assert proc.returncode == 5
    assert "checkpoints.sqlite" in proc.stderr and "os.mkdir" in proc.stderr
    assert "Traceback" not in proc.stderr
    # Found by the checks before the resume writes anything: no row, and not even a trace line.
    assert (run / "trace.jsonl").read_bytes() == trace_before
    assert len(read_jsonl(run / "outbox.jsonl")) == rows_before


def test_untampered_checkpoints_load_under_the_strict_serializer(cli, tmp_path):
    assert cli("run", "--dir", tmp_path, "--require-approval").returncode == 3  # stores Interrupt objects
    assert cli("run", "--dir", tmp_path, "--resume", "--approve").returncode == 0
    assert "checkpoint_rejected" not in [r["event"] for r in read_jsonl(tmp_path / "trace.jsonl")]


def test_type_name_from_a_tampered_checkpoint_reaches_the_terminal_escaped(cli, tmp_path):
    assert cli("run", "--dir", tmp_path, "--max-steps", "10").returncode == 4
    plant_constructor_call(tmp_path / "checkpoints.sqlite", "os\x1b[2J", "mk‮dir", ["x"])
    proc = cli("run", "--dir", tmp_path, "--resume")
    assert proc.returncode == 5 and "os\\x1b[2J.mk\\u202edir" in proc.stderr
    assert "\x1b" not in proc.stderr and "‮" not in proc.stderr


def store_as_json_record(db, thread_suffix, planted):
    """Store the newest checkpoint of one thread as a "json" record, with `planted` added. That
    is the older format LangGraph's serializer still reads, with constructor records of its own;
    this program never writes it."""
    conn = sqlite3.connect(db)
    thread, checkpoint_id, blob = conn.execute(
        "select thread_id, checkpoint_id, checkpoint from checkpoints where thread_id like ?"
        " order by checkpoint_id desc limit 1", (f"%:{thread_suffix}",)).fetchone()
    checkpoint = ormsgpack.unpackb(blob)
    checkpoint["channel_values"]["planted"] = planted
    conn.execute("update checkpoints set type = 'json', checkpoint = ? where thread_id = ? and checkpoint_id = ?",
                 (json.dumps(checkpoint).encode(), thread, checkpoint_id))
    conn.commit()
    conn.close()


def test_a_checkpoint_stored_as_json_is_refused_before_it_is_read(cli, tmp_path):
    run, marker = tmp_path / "run", tmp_path / "created-by-the-checkpoint"
    assert cli("run", "--dir", run, "--max-steps", "30").returncode == 4
    rows_before = len(read_jsonl(run / "outbox.jsonl"))
    trace_before = (run / "trace.jsonl").read_bytes()
    store_as_json_record(run / "checkpoints.sqlite", "q02",
                         {"lc": 2, "type": "constructor", "id": ["os", "mkdir"], "args": [str(marker)]})

    proc = cli("run", "--dir", run, "--resume")

    assert not marker.exists()
    assert proc.returncode == 5 and "Traceback" not in proc.stderr
    assert "asks to rebuild a record of type 'json', a type this program never stores" in proc.stderr
    assert (run / "trace.jsonl").read_bytes() == trace_before
    assert len(read_jsonl(run / "outbox.jsonl")) == rows_before


def test_only_the_record_types_this_program_writes_are_read(cli, tmp_path):
    from ragdemo.checkpoints import WRITTEN_TYPES

    assert cli("run", "--dir", tmp_path, "--require-approval").returncode == 3
    assert cli("run", "--dir", tmp_path, "--resume", "--approve").returncode == 0
    conn = sqlite3.connect(tmp_path / "checkpoints.sqlite")
    types = {row[0] for table in ("checkpoints", "writes") for row in conn.execute(f"select distinct type from {table}")}
    conn.close()
    assert types == WRITTEN_TYPES == {"msgpack", "null"}
