"""A run's head belongs to the folder the run was started in.

The head used to be found through the `instance` written in run.json, a file in the run
folder. Every run with the same provider and data has the same run_id and thread ids, so
someone who could write to the folder could put in the signed run.json of another run that
needed no approval (the README quick start is one), delete decisions.jsonl and the
approval events, and a plain --resume wrote every question that had not yet paused, with
nobody's approval (the second review's F1). Now the head is found from the folder itself,
and run.json must name the instance that head names.

The head also moves on at every resume, so an older copy of the folder put back in its
place is refused once the run has been resumed since (F3), and a copy or a moved folder
finds no head at all.
"""
import json
import os
import shutil
import subprocess
import sys

from conftest import REPO, read_jsonl

OK, USAGE, PAUSED, BUDGET, DAMAGED = 0, 2, 3, 4, 5


def rows(folder):
    path = folder / "outbox.jsonl"
    return sorted(row["id"] for row in read_jsonl(path)) if path.exists() else []


def files(folder):
    return {p.name: p.read_bytes() for p in sorted(folder.iterdir()) if p.is_file()}


def test_another_runs_signed_run_json_cannot_switch_approval_off(cli, tmp_path):
    """The review's swap, in the folder itself."""
    donor, folder = tmp_path / "donor", tmp_path / "run"
    assert cli("run", "--dir", donor).returncode == OK  # the quick start: no approval
    assert cli("run", "--dir", folder, "--require-approval", "--max-steps", "22").returncode == BUDGET
    assert json.loads((donor / "run.json").read_text())["run_id"] == json.loads((folder / "run.json").read_text())["run_id"]
    shutil.copy2(donor / "run.json", folder / "run.json")
    (folder / "decisions.jsonl").unlink()
    trace = [line for line in (folder / "trace.jsonl").read_text().splitlines(keepends=True)
             if '"approval_' not in line]
    (folder / "trace.jsonl").write_text("".join(trace))
    before = files(folder)

    proc = cli("run", "--dir", folder, "--resume")
    assert proc.returncode == DAMAGED and "Traceback" not in proc.stderr
    assert "belongs to another run" in proc.stderr
    assert rows(folder) == [] and files(folder) == before


def test_a_copy_of_a_run_folder_finds_no_head(cli, tmp_path):
    folder, copy = tmp_path / "run", tmp_path / "copy"
    assert cli("run", "--dir", folder, "--max-steps", "22").returncode == BUDGET
    shutil.copytree(folder, copy)
    before = files(copy)
    proc = cli("run", "--dir", copy, "--resume")
    assert proc.returncode == USAGE and "Traceback" not in proc.stderr
    assert "only be resumed in the folder it was started in" in proc.stderr
    assert files(copy) == before
    assert cli("run", "--dir", folder, "--resume").returncode == OK and len(rows(folder)) == 30


def test_a_moved_run_folder_finds_no_head(cli, tmp_path):
    folder, moved = tmp_path / "run", tmp_path / "moved"
    assert cli("run", "--dir", folder, "--max-steps", "22").returncode == BUDGET
    folder.rename(moved)
    proc = cli("run", "--dir", moved, "--resume")
    assert proc.returncode == USAGE and "only be resumed in the folder it was started in" in proc.stderr


def test_an_older_copy_put_back_is_refused_once_the_run_was_resumed(cli, tmp_path):
    """A run without approval writes no decisions, so the head used to stay where it was and
    an old copy put back sent its rows a second time."""
    folder, backup = tmp_path / "run", tmp_path / "backup"
    assert cli("run", "--dir", folder, "--max-steps", "22").returncode == BUDGET
    shutil.copytree(folder, backup)
    assert cli("run", "--dir", folder, "--resume").returncode == OK and len(rows(folder)) == 30
    shutil.rmtree(folder)
    shutil.copytree(backup, folder)
    before = files(folder)
    proc = cli("run", "--dir", folder, "--resume")
    assert proc.returncode == DAMAGED and "is not the version this run saved last" in proc.stderr
    assert files(folder) == before


def test_every_resume_saves_a_new_run_json_and_moves_the_head(cli, tmp_path):
    folder = tmp_path / "run"
    assert cli("run", "--dir", folder, "--max-steps", "10").returncode == BUDGET
    first = json.loads((folder / "run.json").read_text())
    assert cli("run", "--dir", folder, "--resume", "--max-steps", "10").returncode == BUDGET
    second = json.loads((folder / "run.json").read_text())
    assert second["previous_mac"] == first["mac"] != second["mac"]


HOOK = r'''
import os, sys
from ragdemo import cli, runhead
def set_run_json(self, mac):
    os._exit(77)  # run.json is saved; the head still names the version before it
runhead.RunHead.set_run_json = set_run_json
sys.exit(cli.main(sys.argv[1:]))
'''


def test_a_crash_between_the_resume_save_and_the_head_is_repaired(cli, tmp_path):
    folder = tmp_path / "run"
    assert cli("run", "--dir", folder, "--max-steps", "22").returncode == BUDGET
    script = tmp_path / "hook.py"
    script.write_text(HOOK)
    env = {k: v for k, v in os.environ.items() if k != "ANTHROPIC_API_KEY"}
    env.update(PYTHONDONTWRITEBYTECODE="1", PYTHONPATH=str(REPO), RAGDEMO_DATA=str(REPO / "data"))
    proc = subprocess.run([sys.executable, str(script), "run", "--dir", str(folder), "--resume"], cwd=tmp_path,
                          env=env, capture_output=True, text=True, timeout=60)
    assert proc.returncode == 77, proc.stderr
    assert cli("run", "--dir", folder, "--resume").returncode == OK and len(rows(folder)) == 30
