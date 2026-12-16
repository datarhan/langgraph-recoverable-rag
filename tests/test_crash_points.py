"""Kill the process at every checkpoint boundary of one question, then resume.

LangGraph saves a node's output ("writes") first and the next checkpoint after it. A
process that dies between the two leaves a thread whose last checkpoint still lists the
node as pending while its output is already stored. A resume must carry on from there,
not take the thread for finished. Each case below kills a batch at one such point of
q07 (right after each of its put_writes, right before each of its checkpoint saves),
resumes it, and checks that every question was written exactly once.
"""
import os
import subprocess
import sys

import pytest

from conftest import REPO, read_jsonl, run_cli

KILLED = 77
HOOK = r'''
import os, sys
from langgraph.checkpoint.sqlite import SqliteSaver

mode, target, wanted = sys.argv[1], sys.argv[2], int(sys.argv[3])
seen = 0

def counts(config):
    global seen
    if config["configurable"]["thread_id"].endswith(":" + target):
        seen += 1
        if seen == wanted:
            os._exit(77)

def hook(name, before):
    original = getattr(SqliteSaver, name)
    def hooked(self, config, *args, **kwargs):
        if before:
            counts(config)
        result = original(self, config, *args, **kwargs)
        if not before:
            counts(config)
        return result
    setattr(SqliteSaver, name, hooked)

if mode == "after-put-writes":
    hook("put_writes", before=False)
else:
    hook("put", before=True)
from ragdemo.cli import main
code = main(sys.argv[4:])
os._exit(code)
'''

# A plain run of one question: 6 put_writes (input, 5 nodes) and 7 checkpoints.
POINTS = [("after-put-writes", n) for n in range(1, 7)] + [("before-put", n) for n in range(1, 8)]


def run_with_hook(tmp_path, mode: str, n: int, *args: str) -> subprocess.CompletedProcess:
    script = tmp_path / "hook.py"
    script.write_text(HOOK)
    env = {k: v for k, v in os.environ.items() if k != "ANTHROPIC_API_KEY"}
    env.update(PYTHONDONTWRITEBYTECODE="1", PYTHONPATH=str(REPO))
    return subprocess.run([sys.executable, str(script), mode, "q07", str(n), *map(str, args)],
                          cwd=REPO, env=env, capture_output=True, text=True, timeout=60)


@pytest.mark.parametrize("mode,n", POINTS)
def test_a_kill_at_any_checkpoint_boundary_loses_and_duplicates_nothing(tmp_path, mode, n):
    folder = tmp_path / "run"
    killed = run_with_hook(tmp_path, mode, n, "run", "--dir", folder)
    assert killed.returncode == KILLED, killed.stderr

    resumed = run_cli("run", "--dir", folder, "--resume")
    assert resumed.returncode == 0, resumed.stderr
    rows = read_jsonl(folder / "outbox.jsonl")
    assert sorted(row["id"] for row in rows) == [f"q{i:02d}" for i in range(1, 31)]
    assert len({row["key"] for row in rows}) == 30
    trace = read_jsonl(folder / "trace.jsonl")
    assert trace[-1]["event"] == "run_done"
    assert (trace[-1]["completed"], trace[-1]["rejected"], trace[-1]["failed"]) == (30, 0, 0)


@pytest.mark.parametrize("mode,n", [("after-put-writes", 7), ("before-put", 8)])
def test_the_points_above_are_all_there_are(tmp_path, mode, n):
    """One past the last point never fires, so the cases above cover every boundary of q07."""
    assert run_with_hook(tmp_path, mode, n, "run", "--dir", tmp_path / "run").returncode == 0


def test_a_resume_is_refused_while_the_clock_is_behind_the_newest_checkpoint(tmp_path, monkeypatch):
    """LangGraph takes the checkpoint with the largest id as the newest, and the id starts
    with the time it was made. With the clock an hour back, the checkpoints of the resume
    would sort before the old ones and the run would read stale state back. Exit 2 instead,
    with every file of the run as it was; a resume with the right clock then finishes."""
    import time

    from ragdemo import runner
    from ragdemo.errors import UsageError
    from ragdemo.evaluate import load_questions
    from ragdemo.paths import EVAL_SET

    questions, folder = load_questions(EVAL_SET)[:2], tmp_path / "run"
    assert runner.run_batch(folder, questions, require_approval=True) == 3
    before = {p.name: p.read_bytes() for p in sorted(folder.iterdir()) if p.is_file()}
    real = time.time_ns
    monkeypatch.setattr(time, "time_ns", lambda: real() - 3600 * 10**9)
    with pytest.raises(UsageError, match="clock reads 36\\d\\d s earlier than the newest checkpoint"):
        runner.run_batch(folder, questions, resume=True, approve=True)
    assert {p.name: p.read_bytes() for p in sorted(folder.iterdir()) if p.is_file()} == before
    monkeypatch.undo()
    assert runner.run_batch(folder, questions, resume=True, approve=True) == 0
    assert len(read_jsonl(folder / "outbox.jsonl")) == 2
