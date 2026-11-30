"""One writer per run folder: the lock, what a second process sees, and the index swap."""
import fcntl
import os

import pytest

from conftest import read_jsonl


def hold_lock(folder):
    """Take the folder lock the way another ragdemo process would hold it."""
    folder.mkdir(parents=True, exist_ok=True)
    handle = open(folder / ".lock", "a+")
    fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    return handle


def test_second_resume_in_a_locked_folder_exits_2_and_writes_nothing(cli, tmp_path):
    assert cli("run", "--dir", tmp_path, "--max-steps", "10").returncode == 4
    outbox, trace = (tmp_path / "outbox.jsonl").read_bytes(), (tmp_path / "trace.jsonl").read_bytes()
    with hold_lock(tmp_path):
        second = cli("run", "--dir", tmp_path, "--resume")
    assert second.returncode == 2
    assert "in use by another ragdemo process" in second.stderr
    assert "Traceback" not in second.stderr
    assert (tmp_path / "outbox.jsonl").read_bytes() == outbox
    assert (tmp_path / "trace.jsonl").read_bytes() == trace


def test_new_run_and_ask_refuse_a_locked_folder(cli, tmp_path):
    with hold_lock(tmp_path):
        assert cli("run", "--dir", tmp_path).returncode == 2
        asked = cli("ask", "--dir", tmp_path, "--id", "q01")
    assert asked.returncode == 2 and "in use" in asked.stderr and asked.stdout == ""
    assert not (tmp_path / "run.json").exists() and not (tmp_path / "trace.jsonl").exists()


def test_lock_is_released_when_the_process_is_killed(cli, tmp_path):
    assert cli("run", "--dir", tmp_path, "--crash-after-write", "5").returncode == 70  # os._exit, no cleanup
    hold_lock(tmp_path).close()  # would raise BlockingIOError if the dead process still held it
    assert cli("run", "--dir", tmp_path, "--resume").returncode == 0
    assert len(read_jsonl(tmp_path / "outbox.jsonl")) == 30


def test_lock_is_released_after_a_normal_exit_and_a_usage_error(cli, tmp_path):
    assert cli("run", "--dir", tmp_path, "--max-steps", "1").returncode == 4
    assert cli("run", "--dir", tmp_path).returncode == 2  # folder already holds a run
    hold_lock(tmp_path).close()


def test_failed_index_rebuild_leaves_the_old_index_in_place(tmp_path, monkeypatch):
    from ragdemo import index
    from ragdemo.corpus import load_chunks
    from ragdemo.paths import CORPUS_DIR

    chunks = load_chunks(CORPUS_DIR)
    index.build_index(tmp_path / "index.sqlite", chunks)
    good = (tmp_path / "index.sqlite").read_bytes()

    def boom(*args):
        raise RuntimeError("disk full")

    monkeypatch.setattr(index, "_weigh", boom)
    with pytest.raises(RuntimeError):
        index.build_index(tmp_path / "index.sqlite", chunks)
    assert (tmp_path / "index.sqlite").read_bytes() == good
    assert sorted(os.listdir(tmp_path)) == ["index.sqlite"]  # no half-built file left behind


def test_ask_refuses_a_folder_that_holds_a_batch_run(cli, tmp_path):
    """`ask --dir` starts a new trace.jsonl; in a run folder that would erase the run's trace."""
    cli("run", "--dir", tmp_path, "--max-steps", "5")
    trace = (tmp_path / "trace.jsonl").read_bytes()
    asked = cli("ask", "--dir", tmp_path, "--id", "q01")
    assert asked.returncode == 2 and "holds a batch run" in asked.stderr
    assert (tmp_path / "trace.jsonl").read_bytes() == trace
