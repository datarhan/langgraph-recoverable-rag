"""run.json is signed, decision records form a chain, and the run's head, kept next to the
approval key, says where both end.

Someone who can write to the run folder but cannot read the key used to be able to set
"require_approval" to false in run.json, after which a plain --resume wrote everything
unapproved; to put back an older signed run.json; or to delete a rejection from
decisions.jsonl. Each of these now stops the resume with exit 5 and every file as it was.
A crash between writing a file and moving the head on leaves the head one step behind,
which is accepted and repaired, so a crash never turns a good run into exit 5.
"""
import json
import os
import shutil
import sqlite3
import subprocess
import sys
from contextlib import closing
from pathlib import Path

import pytest

from conftest import REPO, read_jsonl
from ragdemo import manifest
from ragdemo.approval_key import KEY_FILE_ENV, key_file, load_key

OK, USAGE, PAUSED, DAMAGED = 0, 2, 3, 5


def head_path(folder):
    from ragdemo.runhead import head_file
    return head_file(key_file(), folder)


def head(folder):
    return json.loads(head_path(folder).read_text())


def rows(folder):
    path = folder / "outbox.jsonl"
    return sorted(row["id"] for row in read_jsonl(path)) if path.exists() else []


def snapshot(folder):
    """Every file of the run folder byte for byte (checkpoints by their rows), and the head."""
    state = {path.name: path.read_bytes() for path in sorted(folder.iterdir())
             if path.is_file() and not path.name.startswith("checkpoints.sqlite")}
    with closing(sqlite3.connect(folder / "checkpoints.sqlite")) as db:
        state["checkpoint rows"] = sorted(db.execute("select * from checkpoints"))
    state["head"] = head_path(folder).read_bytes()
    return state


@pytest.fixture
def paused(cli, tmp_path):
    folder = tmp_path / "run"
    assert cli("run", "--dir", folder, "--require-approval").returncode == PAUSED
    return folder


def test_a_run_json_with_require_approval_set_to_false_releases_nothing(cli, tmp_path):
    """The review's finding. The run stopped at a step cap with four writes waiting and 26
    questions not yet at their outbox node; before, a plain --resume after this edit wrote
    those 26 rows with no approval at all."""
    folder = tmp_path / "run"
    assert cli("run", "--dir", folder, "--require-approval", "--max-steps", "20").returncode == 4
    stored = json.loads((folder / "run.json").read_text())
    (folder / "run.json").write_text(json.dumps({**stored, "require_approval": False}, indent=2) + "\n")
    before = snapshot(folder)
    proc = cli("run", "--dir", folder, "--resume")
    assert proc.returncode == DAMAGED and "run.json does not carry a valid signature" in proc.stderr
    assert snapshot(folder) == before and rows(folder) == []


def test_a_signed_run_json_that_needs_no_approval_in_a_run_with_approvals_is_damage(cli, paused):
    """Only someone holding the key can sign such a file, and still approvals recorded in a run
    that says it needs none mean one of the files was changed."""
    stored = manifest.read(paused)
    flipped = {**stored, "require_approval": False}
    flipped["mac"] = manifest.sign(load_key(paused, create=False), flipped)
    (paused / "run.json").write_text(json.dumps(flipped, indent=2) + "\n")
    with open(head_path(paused), "r+") as file:
        fields = {**json.load(file), "run_json_mac": flipped["mac"]}
        file.seek(0), file.truncate(), file.write(json.dumps(fields))
    proc = cli("run", "--dir", paused, "--resume")
    assert proc.returncode == DAMAGED and "says this run needs no approval" in proc.stderr
    assert rows(paused) == []


def test_a_rejection_too_late_in_a_run_without_approval_is_not_taken_for_damage(cli, tmp_path):
    folder = tmp_path / "run"
    assert cli("run", "--dir", folder, "--crash-after-write", "1").returncode == 70
    late = cli("run", "--dir", folder, "--resume", "--reject", "q01")
    assert late.returncode == OK and "already delivered" in late.stderr
    assert "rejection_too_late" in [e["event"] for e in read_jsonl(folder / "trace.jsonl")]
    assert cli("run", "--dir", folder, "--resume").returncode == OK


def test_an_older_signed_run_json_put_back_is_refused(paused, monkeypatch):
    from ragdemo import runner
    from ragdemo.errors import DamagedRun
    from ragdemo.evaluate import load_questions
    from ragdemo.paths import EVAL_SET

    older = (paused / "run.json").read_bytes()
    with monkeypatch.context() as patch:
        patch.setattr(manifest, "code_hash", lambda: "f" * 64)  # as if ragdemo/*.py had changed
        assert runner.run_batch(paused, load_questions(EVAL_SET), resume=True, accept_code_change=True) == PAUSED
    assert json.loads((paused / "run.json").read_text())["previous_mac"] == json.loads(older)["mac"]
    (paused / "run.json").write_bytes(older)  # signed, and it matches the code again, but it is not the latest
    before = snapshot(paused)
    with pytest.raises(DamagedRun, match="is not the version this run saved last"):
        runner.run_batch(paused, load_questions(EVAL_SET), resume=True, approve=True)
    assert snapshot(paused) == before and rows(paused) == []


@pytest.mark.parametrize("where", ["in_the_middle", "at_the_end"])
def test_a_deleted_rejection_is_refused(cli, paused, where):
    assert cli("run", "--dir", paused, "--resume", "--reject", "q05").returncode == PAUSED
    if where == "in_the_middle":
        assert cli("run", "--dir", paused, "--resume", "--approve", "q01").returncode == PAUSED
    lines = (paused / "decisions.jsonl").read_text().splitlines()
    rejection = next(n for n, line in enumerate(lines) if '"rejected"' in line)
    del lines[rejection]
    (paused / "decisions.jsonl").write_text("".join(line + "\n" for line in lines))
    before = snapshot(paused)
    proc = cli("run", "--dir", paused, "--resume", "--approve")
    assert proc.returncode == DAMAGED and "Traceback" not in proc.stderr
    expected = "out of place in the chain" if where == "in_the_middle" else "records were removed from its end"
    assert expected in proc.stderr
    assert snapshot(paused) == before and "q05" not in rows(paused)


def test_swapped_records_are_refused(cli, paused):
    lines = (paused / "decisions.jsonl").read_text().splitlines()
    lines[3], lines[4] = lines[4], lines[3]
    (paused / "decisions.jsonl").write_text("".join(line + "\n" for line in lines))
    proc = cli("run", "--dir", paused, "--resume", "--approve")
    assert proc.returncode == DAMAGED and "record 4 is out of place in the chain" in proc.stderr


def test_a_head_more_than_one_step_behind_is_refused(cli, paused):
    """Only a crash can leave the head behind, and only by one record."""
    older = head_path(paused).read_bytes()
    assert cli("run", "--dir", paused, "--resume", "--approve", "q01", "q02").returncode == PAUSED
    head_path(paused).write_bytes(older)  # two records ago
    proc = cli("run", "--dir", paused, "--resume")
    assert proc.returncode == DAMAGED and "holds 32 records, but this run wrote 30" in proc.stderr


def test_a_copy_of_a_paused_run_folder_is_refused_even_before_the_original_goes_on(cli, paused, tmp_path):
    copy = tmp_path / "copy"
    shutil.copytree(paused, copy)
    proc = cli("run", "--dir", copy, "--resume", "--approve")
    assert proc.returncode == USAGE and "only be resumed in the folder it was started in" in proc.stderr
    assert rows(copy) == []
    assert cli("run", "--dir", paused, "--resume", "--approve").returncode == OK


def test_a_run_whose_head_is_not_on_this_machine_is_refused_with_a_clear_message(paused, tmp_path):
    """The same key in another place, as on another machine: there is no head there."""
    elsewhere = tmp_path / "other-machine" / "approval.key"
    elsewhere.parent.mkdir(mode=0o700, parents=True)
    shutil.copy2(key_file(), elsewhere)
    before = snapshot_without_head(paused)
    proc = run_with_env(paused, KEY_FILE_ENV, str(elsewhere))
    assert proc.returncode == USAGE and "this run has no head at" in proc.stderr
    assert "can only be resumed" in proc.stderr and "Traceback" not in proc.stderr
    assert snapshot_without_head(paused) == before


def snapshot_without_head(folder):
    return {path.name: path.read_bytes() for path in sorted(folder.iterdir())
            if path.is_file() and not path.name.startswith("checkpoints.sqlite")}


def run_with_env(folder, name, value):
    env = {k: v for k, v in os.environ.items() if k != "ANTHROPIC_API_KEY"}
    env.update({name: value, "PYTHONDONTWRITEBYTECODE": "1"})
    return subprocess.run([sys.executable, "-m", "ragdemo", "run", "--dir", str(folder), "--resume"], cwd=REPO,
                          env=env, capture_output=True, text=True, timeout=60)


def test_a_head_open_to_others_is_refused(cli, paused):
    os.chmod(head_path(paused), 0o644)
    proc = cli("run", "--dir", paused, "--resume", "--approve")
    assert proc.returncode == USAGE and "run head file" in proc.stderr and "chmod 600" in proc.stderr
    assert rows(paused) == []


def test_a_head_that_is_not_one_ragdemo_writes_is_damage(cli, paused):
    head_path(paused).write_text("{}")
    proc = cli("run", "--dir", paused, "--resume")
    assert proc.returncode == DAMAGED and "is not one this version of ragdemo writes" in proc.stderr


# --- crashes between a file and its head -------------------------------------------------------

HOOK = r'''
import os, sys
from ragdemo import cli, decisions, runhead

mode, n, argv = sys.argv[1], int(sys.argv[2]), sys.argv[3:]
calls = {"count": 0}
if mode == "after-a-record":
    real_append = decisions.append_line
    def append_line(path, row):
        real_append(path, row)  # on disk, fsynced; the head is not moved on yet
        calls["count"] += 1
        if calls["count"] == n:
            os._exit(77)
    decisions.append_line = append_line
elif mode == "after-run-json":
    def set_run_json(self, mac):
        os._exit(77)  # run.json is saved; the head still names the version before it
    runhead.RunHead.set_run_json = set_run_json
sys.exit(cli.main(argv))
'''


def run_with_hook(tmp_path, mode, n, *args, pythonpath=REPO):
    script = tmp_path / "hook.py"
    script.write_text(HOOK)
    env = {k: v for k, v in os.environ.items() if k != "ANTHROPIC_API_KEY"}
    env.update(PYTHONDONTWRITEBYTECODE="1", PYTHONPATH=str(pythonpath), RAGDEMO_DATA=str(REPO / "data"))
    return subprocess.run([sys.executable, str(script), mode, str(n), *map(str, args)], cwd=tmp_path, env=env,
                          capture_output=True, text=True, timeout=60)


@pytest.mark.parametrize("n", [1, 17, 30])
def test_a_crash_after_a_shown_record_before_the_head_moved_is_repaired(cli, tmp_path, n):
    folder = tmp_path / "run"
    assert run_with_hook(tmp_path, "after-a-record", n, "run", "--dir", folder, "--require-approval").returncode == 77
    assert len(read_jsonl(folder / "decisions.jsonl")) == head(folder)["decisions"] + 1
    assert cli("run", "--dir", folder, "--resume").returncode == PAUSED
    assert head(folder)["decisions"] == len(read_jsonl(folder / "decisions.jsonl")) == 30
    assert cli("run", "--dir", folder, "--resume", "--approve").returncode == OK
    assert len(rows(folder)) == 30


@pytest.mark.parametrize("n", [1, 2, 29, 30])
def test_a_crash_after_a_decision_before_the_head_moved_is_repaired(cli, paused, tmp_path, n):
    assert run_with_hook(tmp_path, "after-a-record", n, "run", "--dir", paused, "--resume",
                         "--approve").returncode == 77
    records = read_jsonl(paused / "decisions.jsonl")
    assert len(records) == 30 + n and head(paused)["decisions"] == 30 + n - 1
    assert cli("run", "--dir", paused, "--resume", "--approve").returncode == OK
    assert len(rows(paused)) == 30
    records = read_jsonl(paused / "decisions.jsonl")
    assert head(paused)["decisions"] == len(records) and head(paused)["last_decision_mac"] == records[-1]["mac"]


def test_a_torn_last_record_is_cut_off_not_refused(cli, paused):
    with open(paused / "decisions.jsonl", "a") as decisions:
        decisions.write('{"v": 2, "seq": 31, "prev": "')
    assert cli("run", "--dir", paused, "--resume", "--approve").returncode == OK
    assert len(read_jsonl(paused / "decisions.jsonl")) == 60 == head(paused)["decisions"]


def test_a_crash_after_run_json_was_saved_before_the_head_moved_is_repaired(cli, paused, tmp_path):
    code = tmp_path / "code"
    shutil.copytree(REPO / "ragdemo", code / "ragdemo", ignore=shutil.ignore_patterns("__pycache__"))
    with open(code / "ragdemo" / "tools.py", "a") as tools:
        tools.write("\n# changed after the run started\n")
    proc = run_with_hook(tmp_path, "after-run-json", 0, "run", "--dir", paused, "--resume", "--accept-code-change",
                         pythonpath=code)
    assert proc.returncode == 77, proc.stderr
    stored = json.loads((paused / "run.json").read_text())
    assert head(paused)["run_json_mac"] == stored["previous_mac"] != stored["mac"]
    env = {k: v for k, v in os.environ.items() if k != "ANTHROPIC_API_KEY"}
    env.update(PYTHONDONTWRITEBYTECODE="1", PYTHONPATH=str(code), RAGDEMO_DATA=str(REPO / "data"))
    resumed = subprocess.run([sys.executable, "-m", "ragdemo", "run", "--dir", str(paused), "--resume",
                              "--approve"], cwd=tmp_path, env=env, capture_output=True, text=True, timeout=60)
    assert resumed.returncode == OK, resumed.stderr
    assert head(paused)["run_json_mac"] == json.loads((paused / "run.json").read_text())["mac"]


# --- key_id is a field of the signed file, not a reason to look for another key ------------------

def test_a_tampered_key_id_in_run_json_is_damage(cli, paused):
    stored = json.loads((paused / "run.json").read_text())
    stored["key_id"] = "0" * len(stored["key_id"])
    (paused / "run.json").write_text(json.dumps(stored, indent=2) + "\n")
    before = snapshot(paused)
    proc = cli("run", "--dir", paused, "--resume", "--approve")
    assert proc.returncode == DAMAGED and "does not carry a valid signature" in proc.stderr
    assert "Traceback" not in proc.stderr and snapshot(paused) == before and rows(paused) == []


def test_a_resume_with_another_key_file_says_so(paused, tmp_path):
    other = tmp_path / "other-key" / "approval.key"
    other.parent.mkdir(mode=0o700)
    other.write_bytes(os.urandom(32))
    os.chmod(other, 0o600)
    before = snapshot_without_head(paused)
    proc = run_with_env(paused, KEY_FILE_ENV, str(other))
    assert proc.returncode == USAGE and "signed with another approval key" in proc.stderr
    assert snapshot_without_head(paused) == before
