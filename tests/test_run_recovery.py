"""Batch runs as real processes: crash, resume, idempotent writes, approval, caps."""
import json

from conftest import events, read_jsonl


def outbox_keys(folder):
    return [row["key"] for row in read_jsonl(folder / "outbox.jsonl")]


def done_steps(folder):
    return [r["step"] for r in read_jsonl(folder / "trace.jsonl") if r["event"] == "step_done"]


def test_plain_run_writes_30_rows(cli, tmp_path):
    proc = cli("run", "--dir", tmp_path)
    assert proc.returncode == 0, proc.stderr
    assert len(set(outbox_keys(tmp_path))) == 30
    last = read_jsonl(tmp_path / "trace.jsonl")[-1]
    assert last["event"] == "run_done" and last["completed"] == 30 and last["failed"] == 0
    assert len(done_steps(tmp_path)) == 150


def test_crash_after_fifth_write_then_resume(cli, tmp_path):
    crashed = cli("run", "--dir", tmp_path, "--crash-after-write", "5")
    assert crashed.returncode == 70
    assert len(outbox_keys(tmp_path)) == 5
    before = read_jsonl(tmp_path / "trace.jsonl")
    assert before[-1]["event"] == "crash_injected"
    # the crash hit after the row was on disk but before the step was marked done
    assert "q05:outbox" not in done_steps(tmp_path)

    resumed = cli("run", "--dir", tmp_path, "--resume")
    assert resumed.returncode == 0, resumed.stderr
    keys = outbox_keys(tmp_path)
    assert len(keys) == len(set(keys)) == 30
    steps = done_steps(tmp_path)
    assert len(steps) == len(set(steps)) == 150

    after = read_jsonl(tmp_path / "trace.jsonl")
    assert after[: len(before)] == before  # append-only
    skipped = [r for r in after if r["event"] == "write_skipped"]
    assert [r["qid"] for r in skipped] == ["q05"]  # the one replayed write
    assert [r["seq"] for r in after] == list(range(1, len(after) + 1))


def test_resume_does_not_rerun_finished_model_steps(cli, tmp_path):
    cli("run", "--dir", tmp_path, "--crash-after-write", "5")
    cli("run", "--dir", tmp_path, "--resume")
    starts = [r["step"] for r in read_jsonl(tmp_path / "trace.jsonl") if r["event"] == "step_start"]
    assert starts.count("q01:answerer") == 1
    assert starts.count("q05:answerer") == 1
    assert starts.count("q05:outbox") == 2  # cut short once, finished once


def test_resuming_a_finished_run_changes_nothing(cli, tmp_path):
    cli("run", "--dir", tmp_path)
    again = cli("run", "--dir", tmp_path, "--resume")
    assert again.returncode == 0
    assert len(outbox_keys(tmp_path)) == 30
    assert len(done_steps(tmp_path)) == 150


def test_torn_last_outbox_line_is_dropped_and_rewritten(cli, tmp_path):
    cli("run", "--dir", tmp_path, "--crash-after-write", "5")
    with open(tmp_path / "outbox.jsonl", "a") as f:
        f.write('{"key": "half-writ')  # a write cut off by power loss
    assert cli("run", "--dir", tmp_path, "--resume").returncode == 0
    keys = outbox_keys(tmp_path)
    assert len(keys) == len(set(keys)) == 30


def test_step_done_but_not_checkpointed_is_traced_as_replay(cli, tmp_path):
    """A crash between a node finishing and LangGraph saving its checkpoint."""
    cli("run", "--dir", tmp_path, "--max-steps", "3")
    (tmp_path / "checkpoints.sqlite").unlink()  # lose the checkpoints, keep the trace
    assert cli("run", "--dir", tmp_path, "--resume").returncode == 0
    names = events(tmp_path / "trace.jsonl")
    assert names.count("step_replayed") == 3
    steps = done_steps(tmp_path)
    assert len(steps) == len(set(steps)) == 150


def test_approval_pause_and_approve(cli, tmp_path):
    paused = cli("run", "--dir", tmp_path, "--require-approval")
    assert paused.returncode == 3
    outbox = tmp_path / "outbox.jsonl"
    assert not outbox.exists() or outbox.stat().st_size == 0
    trace = read_jsonl(tmp_path / "trace.jsonl")
    assert sum(r["event"] == "approval_required" for r in trace) == 30
    assert trace[-1] == {"seq": len(trace), "event": "run_paused", "pending": 30}

    still_paused = cli("run", "--dir", tmp_path, "--resume")
    assert still_paused.returncode == 3
    assert not outbox.exists() or outbox.stat().st_size == 0

    approved = cli("run", "--dir", tmp_path, "--resume", "--approve")
    assert approved.returncode == 0, approved.stderr
    assert len(outbox_keys(tmp_path)) == 30
    names = events(tmp_path / "trace.jsonl")
    assert names.count("approval_granted") == 30
    starts = [r["step"] for r in read_jsonl(tmp_path / "trace.jsonl") if r["event"] == "step_start"]
    assert starts.count("q01:answerer") == 1  # approval did not redo the model work


def test_step_cap_exits_4_and_can_be_resumed(cli, tmp_path):
    capped = cli("run", "--dir", tmp_path, "--max-steps", "10")
    assert capped.returncode == 4
    names = events(tmp_path / "trace.jsonl")
    assert names.count("step_done") == 10 and names[-1] == "budget_exceeded"
    assert cli("run", "--dir", tmp_path, "--resume").returncode == 0
    assert len(outbox_keys(tmp_path)) == 30


def test_cost_cap_exits_4(cli, tmp_path):
    capped = cli("run", "--dir", tmp_path, "--max-cost", "0.01")
    assert capped.returncode == 4
    last = read_jsonl(tmp_path / "trace.jsonl")[-1]
    assert last["event"] == "budget_exceeded" and last["kind"] == "cost"


def test_run_refuses_a_folder_that_already_holds_a_run(cli, tmp_path):
    cli("run", "--dir", tmp_path, "--max-steps", "1")
    assert cli("run", "--dir", tmp_path).returncode == 2
    assert cli("run", "--dir", tmp_path / "empty", "--resume").returncode == 2


def test_outbox_rows_have_the_documented_fields(cli, tmp_path):
    cli("run", "--dir", tmp_path)
    rows = read_jsonl(tmp_path / "outbox.jsonl")
    assert all(set(r) == {"key", "id", "status", "answer", "citations", "answered_by"} for r in rows)
    assert {label for r in rows for label in r["answered_by"].values()} == {"scripted"}
    assert [r["id"] for r in rows] == [f"q{n:02d}" for n in range(1, 31)]
    assert json.dumps(rows[0])


def test_question_fails_when_both_providers_are_down_and_resume_retries_it(tmp_path, monkeypatch):
    """Exit code 1: the batch goes on past a question nobody could answer."""
    from ragdemo import runner
    from ragdemo.evaluate import load_questions
    from ragdemo.paths import EVAL_SET
    from ragdemo.providers.base import TransientProviderError
    from ragdemo.providers.scripted import ScriptedProvider

    class DownForQ02(ScriptedProvider):
        def complete(self, request):
            if request.qid == "q02":
                raise TransientProviderError("503")
            return super().complete(request)

    questions = load_questions(EVAL_SET)
    monkeypatch.setattr(runner, "ScriptedProvider", DownForQ02)
    code = runner.run_batch(tmp_path, questions, wrap_provider=lambda p: DownForQ02(),
                            sleep=lambda seconds: None)
    assert code == 1
    trace = read_jsonl(tmp_path / "trace.jsonl")
    assert [r["qid"] for r in trace if r["event"] == "question_failed"] == ["q02"]
    assert trace[-1] == {"seq": len(trace), "event": "run_done", "completed": 29, "rejected": 0,
                         "failed": 1, "fallbacks": 0}
    assert len(outbox_keys(tmp_path)) == 29

    monkeypatch.undo()  # the providers are back
    assert runner.run_batch(tmp_path, questions, resume=True) == 0
    assert len(set(outbox_keys(tmp_path))) == 30


def test_require_approval_cannot_be_added_on_resume(cli, tmp_path):
    """Rows may already have gone out without approval, so the flag is fixed at the start
    (run.json is signed). The resume is refused and changes nothing; a new run takes it."""
    assert cli("run", "--dir", tmp_path, "--max-steps", "7").returncode == 4  # q01 done, q02 mid-way
    before = {path.name: path.read_bytes() for path in tmp_path.iterdir() if path.is_file()}
    refused = cli("run", "--dir", tmp_path, "--resume", "--require-approval")
    assert refused.returncode == 2 and "start a new run with --require-approval" in refused.stderr
    assert {path.name: path.read_bytes() for path in tmp_path.iterdir() if path.is_file()} == before
    assert json.loads((tmp_path / "run.json").read_text())["require_approval"] is False
    assert cli("run", "--dir", tmp_path, "--resume").returncode == 0
    assert len(set(outbox_keys(tmp_path))) == 30
