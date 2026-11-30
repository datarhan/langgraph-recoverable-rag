"""Half-written and damaged lines in trace.jsonl and outbox.jsonl."""
import json

import pytest

from conftest import read_jsonl
from ragdemo.errors import DamagedRun
from ragdemo.outbox import Outbox
from ragdemo.trace import FileTracer, MemoryTracer, read_trace


def test_torn_last_trace_line_is_cut_off_and_the_run_resumes(cli, tmp_path):
    assert cli("run", "--dir", tmp_path, "--crash-after-write", "5").returncode == 70
    whole = read_jsonl(tmp_path / "trace.jsonl")
    with open(tmp_path / "trace.jsonl", "a") as f:
        f.write('{"seq": %d, "event": "step_st' % (len(whole) + 1))  # the process died mid-line
    resumed = cli("run", "--dir", tmp_path, "--resume")
    assert resumed.returncode == 0, resumed.stderr
    trace = read_jsonl(tmp_path / "trace.jsonl")  # every line parses again
    assert trace[: len(whole)] == whole
    repaired = trace[len(whole)]
    assert repaired["event"] == "trace_repaired" and repaired["dropped_bytes"] > 0
    assert len(read_jsonl(tmp_path / "outbox.jsonl")) == 30


def test_seq_of_a_torn_line_is_not_given_to_another_event(tmp_path):
    path = tmp_path / "trace.jsonl"
    tracer = FileTracer(path)
    tracer.emit("a")
    tracer.emit("b")
    tracer.close()
    with open(path, "a") as f:
        f.write('{"seq": 3, "event": "c"')  # seq 3 reached the disk in part
    tracer = FileTracer(path)
    tracer.emit("d")
    seqs = [row["seq"] for row in read_trace(path)]
    assert seqs == [1, 2, 4, 5]  # 3 stays burnt: trace_repaired is 4, "d" is 5
    assert len(seqs) == len(set(seqs))


def test_seq_continues_from_the_highest_seq_not_from_the_line_count(tmp_path):
    path = tmp_path / "trace.jsonl"
    path.write_text('{"seq": 1, "event": "a"}\n\n{"seq": 7, "event": "b"}\n')
    FileTracer(path).emit("c")
    assert [row["seq"] for row in read_trace(path)] == [1, 7, 8]


def test_damaged_line_in_the_middle_of_the_trace_is_reported_not_repaired(cli, tmp_path):
    assert cli("run", "--dir", tmp_path, "--max-steps", "10").returncode == 4
    path = tmp_path / "trace.jsonl"
    lines = path.read_text().splitlines(keepends=True)
    lines[3] = '{"seq": 4, "event": "step_do\n'
    path.write_text("".join(lines))
    damaged = path.read_bytes()
    proc = cli("run", "--dir", tmp_path, "--resume")
    assert proc.returncode == 5
    assert "trace.jsonl" in proc.stderr and "line 4" in proc.stderr
    assert "Traceback" not in proc.stderr
    assert path.read_bytes() == damaged  # left exactly as found


def test_damaged_line_in_the_middle_of_the_outbox_is_reported_not_repaired(cli, tmp_path):
    assert cli("run", "--dir", tmp_path, "--crash-after-write", "5").returncode == 70
    path = tmp_path / "outbox.jsonl"
    lines = path.read_text().splitlines(keepends=True)
    lines[1] = lines[1][:20] + "\n"
    path.write_text("".join(lines))
    damaged = path.read_bytes()
    proc = cli("run", "--dir", tmp_path, "--resume")
    assert proc.returncode == 5
    assert "outbox.jsonl" in proc.stderr and "line 2" in proc.stderr
    assert "Traceback" not in proc.stderr
    assert path.read_bytes() == damaged


def test_outbox_line_that_is_json_but_has_no_key_is_damage(tmp_path):
    path = tmp_path / "outbox.jsonl"
    path.write_text('{"id": "q01"}\n{"key": "k2", "id": "q02"}\n')
    with pytest.raises(DamagedRun, match="line 1"):
        Outbox(path, MemoryTracer())


def test_torn_last_outbox_line_is_cut_off_without_rewriting_the_rows_before_it(tmp_path):
    path = tmp_path / "outbox.jsonl"
    good = '{"key": "k1", "id": "q01"}\n'
    path.write_text(good + '{"key": "k2", "id": "q0')
    outbox = Outbox(path, MemoryTracer())
    assert outbox.keys == {"k1"} and path.read_text() == good
    assert outbox.append("k2", {"id": "q02"}, "q02", "q02:outbox") is True
    assert [json.loads(line)["key"] for line in path.read_text().splitlines()] == ["k1", "k2"]


def test_reading_a_trace_with_a_torn_last_line_does_not_raise(tmp_path):
    path = tmp_path / "trace.jsonl"
    path.write_text('{"seq": 1, "event": "a"}\n{"seq": 2, "ev')
    assert read_trace(path) == [{"seq": 1, "event": "a"}]
