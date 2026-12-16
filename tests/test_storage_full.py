"""A disk that fills up, or a file that cannot be written, in the middle of a batch.

On a real disk SQLite usually fails first ("database or disk is full"), not one of the JSONL
appends. Either way the batch stops at once (exit 6), traces question_failed and run_failed
if the disk still takes them, leaves no half-written line, and --resume finishes the batch
once there is space again. SQLite's own limit (PRAGMA max_page_count) gives a real
SQLITE_FULL error here, without a disk image.
"""
import errno
import os
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest
from langgraph.checkpoint.sqlite import SqliteSaver

from conftest import REPO, read_jsonl
from ragdemo import approval_key, cli, index, runner
from ragdemo.errors import DamagedRun, StorageFailed, storage_failure
from ragdemo.evaluate import load_questions
from ragdemo.paths import EVAL_SET
from ragdemo.trace import FileTracer, read_trace

QUESTIONS = load_questions(EVAL_SET)
OK, PAUSED, STORAGE = 0, 3, 6


def run(folder, **kwargs):
    return runner.run_batch(folder, QUESTIONS, **kwargs)


def events(folder):
    return [row["event"] for row in read_jsonl(folder / "trace.jsonl")]


def outbox_keys(folder):
    path = folder / "outbox.jsonl"
    return [row["key"] for row in read_jsonl(path)] if path.exists() else []


def snapshot(folder):
    return {p.name: p.read_bytes() for p in sorted(Path(folder).iterdir()) if p.is_file()}


def sqlite_full_from_put(monkeypatch, n):
    """From the n-th checkpoint on, the checkpoint file may not grow: the next write that needs
    a new page fails with SQLite's own SQLITE_FULL, as on a disk with no space left."""
    real_put = SqliteSaver.put
    calls = {"count": 0}

    def put(self, *args, **kwargs):
        calls["count"] += 1
        if calls["count"] == n:
            pages = self.conn.execute("PRAGMA page_count").fetchone()[0]
            self.conn.execute(f"PRAGMA max_page_count = {pages}")
        return real_put(self, *args, **kwargs)

    monkeypatch.setattr(SqliteSaver, "put", put)


def full_disk_from(monkeypatch, start):
    """From the first os.write whose bytes contain `start` on, every os.write fails with ENOSPC."""
    real_write = os.write
    state = {"full": False}

    def write(fd, data):
        if state["full"] or start in bytes(data):
            state["full"] = True
            raise OSError(errno.ENOSPC, os.strerror(errno.ENOSPC))
        return real_write(fd, data)

    monkeypatch.setattr(os, "write", write)


def real_sqlite_error(name):
    """An error raised by SQLite itself, so it carries sqlite_errorname like the real thing."""
    try:
        if name == "SQLITE_CANTOPEN":
            sqlite3.connect("/nonexistent-folder/x.sqlite")
        raise AssertionError(name)
    except sqlite3.OperationalError as error:
        assert error.sqlite_errorname == name
        return error


# --- the batch -----------------------------------------------------------------------------------

def test_sqlite_full_in_the_middle_of_a_batch_stops_it_and_resume_finishes_it(tmp_path, monkeypatch):
    folder = tmp_path / "run"
    with monkeypatch.context() as patch:
        sqlite_full_from_put(patch, 40)
        with pytest.raises(StorageFailed, match="database or disk is full.*continue it with --resume"):
            run(folder)
    trace = read_jsonl(folder / "trace.jsonl")
    assert trace[-2]["event"] == "question_failed" and "database or disk is full" in trace[-2]["error"]
    assert trace[-1]["event"] == "run_failed"
    stopped_at = trace[-2]["qid"]
    assert not any(row.get("qid", "") > stopped_at for row in trace)  # nothing ran after it
    keys = outbox_keys(folder)
    assert len(keys) == len(set(keys)) < 30
    assert run(folder, resume=True) == OK
    keys = outbox_keys(folder)
    assert len(keys) == len(set(keys)) == 30


def test_a_trace_line_that_cannot_be_written_stops_the_batch_and_leaves_the_trace_whole(tmp_path, monkeypatch):
    folder = tmp_path / "run"
    with monkeypatch.context() as patch:
        full_disk_from(patch, b'"step": "q05:retriever"')  # inside a node: the trace line of a step
        with pytest.raises(StorageFailed, match="No space left on device: '.*trace.jsonl'"):
            run(folder)
    raw = (folder / "trace.jsonl").read_bytes()
    assert raw.endswith(b"\n") and len(read_trace(folder / "trace.jsonl")) == raw.count(b"\n")
    assert events(folder)[-1] == "step_done"  # q05's planner; nothing after it reached the disk
    assert len(outbox_keys(folder)) == 4
    assert run(folder, resume=True) == OK  # the error LangGraph saved for q05 does not block it
    keys = outbox_keys(folder)
    assert len(keys) == len(set(keys)) == 30


def test_an_outbox_append_on_a_full_disk_is_cut_back_and_stops_the_batch(tmp_path, monkeypatch):
    folder = tmp_path / "run"
    with monkeypatch.context() as patch:
        full_disk_from(patch, b'"id": "q03"')  # the outbox row of q03; the disk stays full after it
        with pytest.raises(StorageFailed, match="outbox.jsonl.*continue it with --resume"):
            run(folder)
    assert (folder / "outbox.jsonl").read_bytes().count(b"\n") == 2  # q01 and q02, whole
    assert run(folder, resume=True) == OK and len(set(outbox_keys(folder))) == 30


def test_a_paused_run_stops_cleanly_when_a_record_cannot_be_written(tmp_path, monkeypatch):
    folder = tmp_path / "run"
    with monkeypatch.context() as patch:
        full_disk_from(patch, b'"kind": "shown"')  # the first "shown" record
        with pytest.raises(StorageFailed, match="decisions.jsonl"):
            run(folder, require_approval=True)
    assert not (folder / "decisions.jsonl").exists() or (folder / "decisions.jsonl").read_bytes() == b""
    assert run(folder, resume=True) == PAUSED  # the write is shown again, and recorded this time
    assert run(folder, resume=True, approve=True) == OK and len(set(outbox_keys(folder))) == 30


def test_resume_on_a_disk_that_is_still_full_is_not_reported_as_damage(tmp_path, monkeypatch):
    folder = tmp_path / "run"
    assert run(folder, max_steps=30) == 4
    before = snapshot(folder)
    error = real_sqlite_error("SQLITE_CANTOPEN")

    def get_tuple(self, config):
        raise error

    with monkeypatch.context() as patch:
        patch.setattr(SqliteSaver, "get_tuple", get_tuple)
        with pytest.raises(StorageFailed, match="unable to open database file.*Nothing was changed"):
            run(folder, resume=True)
    assert snapshot(folder) == before
    assert run(folder, resume=True) == OK


def test_cli_exit_6_with_one_line_and_no_traceback_then_resume(tmp_path):
    folder = tmp_path / "run"
    hook = tmp_path / "hook.py"
    hook.write_text(
        "import sys\n"
        "from langgraph.checkpoint.sqlite import SqliteSaver\n"
        "from ragdemo import cli\n"
        "real, calls = SqliteSaver.put, []\n"
        "def put(self, *a, **k):\n"
        "    calls.append(1)\n"
        "    if len(calls) == 25:\n"
        "        pages = self.conn.execute('PRAGMA page_count').fetchone()[0]\n"
        "        self.conn.execute(f'PRAGMA max_page_count = {pages}')\n"
        "    return real(self, *a, **k)\n"
        "SqliteSaver.put = put\n"
        "sys.exit(cli.main(sys.argv[1:]))\n")
    env = {k: v for k, v in os.environ.items() if k != "ANTHROPIC_API_KEY"}
    env.update(PYTHONDONTWRITEBYTECODE="1", PYTHONPATH=str(REPO), RAGDEMO_DATA=str(REPO / "data"))
    full = subprocess.run([sys.executable, str(hook), "run", "--dir", str(folder)], cwd=tmp_path, env=env,
                          capture_output=True, text=True, timeout=120)
    assert full.returncode == STORAGE and "Traceback" not in full.stderr
    assert full.stderr.strip().splitlines() == [
        "error: SQLite could not write or open a database file (database or disk is full). The batch "
        "stopped here. Free some space, then continue it with --resume"]
    resumed = subprocess.run([sys.executable, "-m", "ragdemo", "run", "--dir", str(folder), "--resume"],
                             cwd=REPO, env=env, capture_output=True, text=True, timeout=120)
    assert resumed.returncode == OK, resumed.stderr
    assert len(set(outbox_keys(folder))) == 30


# --- free space before the index -----------------------------------------------------------------

def little_space(monkeypatch, free_bytes=10_000_000):
    real = index.shutil.disk_usage

    def disk_usage(path):
        usage = real(path)
        return usage._replace(free=free_bytes)

    monkeypatch.setattr(index.shutil, "disk_usage", disk_usage)


def test_a_new_run_without_room_for_the_index_starts_nothing(tmp_path, monkeypatch):
    folder = tmp_path / "run"
    little_space(monkeypatch)
    with pytest.raises(StorageFailed, match=r"not enough free space .* for the search index: it needs about "
                                            r"12\.1 MB and 10\.0 MB are free\. Nothing was changed"):
        run(folder)
    assert sorted(p.name for p in folder.iterdir()) == [".lock"]
    monkeypatch.undo()
    assert run(folder) == OK  # the same command works once there is room


def test_a_resume_without_room_for_the_index_changes_nothing(tmp_path, monkeypatch):
    folder = tmp_path / "run"
    assert run(folder, max_steps=30) == 4
    before = snapshot(folder)
    little_space(monkeypatch)
    with pytest.raises(StorageFailed, match="Nothing was changed. Free some space, then run the command again"):
        run(folder, resume=True)
    assert snapshot(folder) == before


def test_ask_without_room_for_the_index_exits_6_with_one_line(tmp_path, monkeypatch, capsys):
    little_space(monkeypatch)
    code = cli.main(["ask", "--dir", str(tmp_path / "ask"), "How long do refunds take?"])
    err = capsys.readouterr().err.strip().splitlines()
    assert code == STORAGE and len(err) == 1
    assert "not enough free space" in err[0] and err[0].endswith("then run the command again")
    assert not (tmp_path / "ask" / "index.sqlite").exists()


def test_the_estimate_is_above_the_real_index(tmp_path):
    from ragdemo.corpus import load_chunks
    from ragdemo.paths import CORPUS_DIR

    chunks = load_chunks(CORPUS_DIR)
    for degrade in (None, "retrieval"):
        index.build_index(tmp_path / "index.sqlite", chunks, degrade=degrade)
        size = (tmp_path / "index.sqlite").stat().st_size
        assert size < index.bytes_needed(chunks, degrade) < size * 1.25 + 2 * index.SPACE_MARGIN


# --- the pieces ----------------------------------------------------------------------------------

def test_a_trace_write_that_fails_is_cut_back_and_names_the_file(tmp_path, monkeypatch):
    path = tmp_path / "trace.jsonl"
    tracer = FileTracer(path)
    tracer.emit("a")
    real_write = os.write

    def half_then_full(fd, data):
        monkeypatch.setattr(os, "write", lambda fd, data: (_ for _ in ()).throw(OSError(errno.ENOSPC, "full")))
        return real_write(fd, bytes(data)[:5])

    monkeypatch.setattr(os, "write", half_then_full)
    with pytest.raises(OSError) as raised:
        tracer.emit("b", text="x" * 100)
    monkeypatch.undo()
    assert raised.value.errno == errno.ENOSPC and raised.value.filename == str(path)
    assert [row["event"] for row in read_trace(path)] == ["a"] and path.read_bytes().endswith(b"\n")
    tracer.emit("c")
    assert [(row["seq"], row["event"]) for row in read_trace(path)] == [(1, "a"), (3, "c")]


def test_a_key_that_cannot_be_written_leaves_no_key_file(tmp_path, monkeypatch):
    path = tmp_path / "keys" / "approval.key"
    real_write = os.write
    monkeypatch.setattr(os, "write", lambda fd, data: (_ for _ in ()).throw(OSError(errno.ENOSPC, "full")))
    with pytest.raises(approval_key.ApprovalKeyError, match="cannot be used"):
        approval_key.load_key(tmp_path / "run", create=True, path=path)
    monkeypatch.setattr(os, "write", real_write)
    assert sorted(p.name for p in path.parent.iterdir()) == []  # no short key, no scratch file
    assert len(approval_key.load_key(tmp_path / "run", create=True, path=path)) == approval_key.KEY_BYTES


def test_which_errors_count_as_storage():
    assert storage_failure(OSError(errno.ENOSPC, "No space left on device")) is not None
    assert storage_failure(PermissionError(errno.EACCES, "Permission denied")) is not None
    assert storage_failure(real_sqlite_error("SQLITE_CANTOPEN")) is not None
    assert storage_failure(sqlite3.OperationalError("no such table: checkpoints")) is None
    assert storage_failure(ConnectionError("reset by peer")) is None
    assert storage_failure(DamagedRun("x")) is None
