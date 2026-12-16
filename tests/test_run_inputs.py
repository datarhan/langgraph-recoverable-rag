"""run.json records what a run was started with; --resume refuses when it no longer matches."""
import json
import os
import shutil
import subprocess
import sys

import pytest

from conftest import REPO, read_jsonl
from ragdemo import manifest, runner
from ragdemo.errors import UsageError
from ragdemo.evaluate import load_questions
from ragdemo.paths import EVAL_SET

SHA256_HEX = 64


@pytest.fixture
def cli_with_own_data(tmp_path):
    """The CLI pointed at a private copy of data/, so a test can change the inputs."""
    data = tmp_path / "data"
    shutil.copytree(REPO / "data", data)

    def run(*args):
        env = {k: v for k, v in os.environ.items() if k != "ANTHROPIC_API_KEY"}
        env.update(RAGDEMO_DATA=str(data), PYTHONDONTWRITEBYTECODE="1")
        return subprocess.run([sys.executable, "-m", "ragdemo", *map(str, args)], cwd=REPO, env=env,
                              capture_output=True, text=True, timeout=60)
    return run, data


def test_run_json_records_hashes_of_every_input_and_the_versions(cli, tmp_path):
    cli("run", "--dir", tmp_path, "--max-steps", "1")
    stored = json.loads((tmp_path / "run.json").read_text())
    assert set(stored["inputs"]) == {"corpus", "questions", "glossary", "code"}
    assert all(len(value) == SHA256_HEX for value in stored["inputs"].values())
    assert stored["provider"] == "scripted" and stored["model"] is None
    assert set(stored["versions"]) == {"ragdemo", "langgraph", "langgraph-checkpoint", "langgraph-checkpoint-sqlite"}


def edit_corpus(data):
    page = data / "corpus" / "refunds.md"
    page.write_text(page.read_text().replace("30 days", "45 days"))


def edit_glossary(data):
    path = data / "glossary.json"
    glossary = json.loads(path.read_text())
    glossary["groups"].append(["invoice", "bill of sale"])
    path.write_text(json.dumps(glossary))


def edit_questions(data):
    path = data / "eval_set.jsonl"
    path.write_text(path.read_text().replace("free trial last", "free trial run"))


@pytest.mark.parametrize("edit, name", [(edit_corpus, "corpus"), (edit_glossary, "glossary"),
                                        (edit_questions, "questions")], ids=lambda v: getattr(v, "__name__", v))
def test_resume_refuses_and_names_the_input_that_changed(cli_with_own_data, tmp_path, edit, name):
    run, data = cli_with_own_data
    folder = tmp_path / "run"
    assert run("run", "--dir", folder, "--max-steps", "10").returncode == 4
    trace = (folder / "trace.jsonl").read_bytes()
    edit(data)
    proc = run("run", "--dir", folder, "--resume")
    assert proc.returncode == 2
    assert f"{name} changed" in proc.stderr and "Traceback" not in proc.stderr
    assert (folder / "trace.jsonl").read_bytes() == trace  # refused before anything was written
    # there is no override for data: the code-change flag does not let it through
    assert run("run", "--dir", folder, "--resume", "--accept-code-change").returncode == 2


def test_resume_with_unchanged_inputs_still_works(cli_with_own_data, tmp_path):
    run, _ = cli_with_own_data
    assert run("run", "--dir", tmp_path / "run", "--max-steps", "10").returncode == 4
    assert run("run", "--dir", tmp_path / "run", "--resume").returncode == 0


def test_resume_after_a_code_change_needs_an_explicit_flag_and_traces_it(tmp_path, monkeypatch):
    questions = load_questions(EVAL_SET)
    assert runner.run_batch(tmp_path, questions, max_steps=10) == 4
    old = json.loads((tmp_path / "run.json").read_text())["inputs"]["code"]
    monkeypatch.setattr(manifest, "code_hash", lambda: "f" * SHA256_HEX)  # as if ragdemo/*.py changed

    with pytest.raises(UsageError, match="code changed.*--accept-code-change"):
        runner.run_batch(tmp_path, questions, resume=True)

    assert runner.run_batch(tmp_path, questions, resume=True, accept_code_change=True) == 0
    accepted = [r for r in read_jsonl(tmp_path / "trace.jsonl") if r["event"] == "code_change_accepted"]
    assert accepted == [{"seq": accepted[0]["seq"], "event": "code_change_accepted",
                         "was": old[:12], "now": "f" * 12}]
    assert json.loads((tmp_path / "run.json").read_text())["inputs"]["code"] == "f" * SHA256_HEX
    assert runner.run_batch(tmp_path, questions, resume=True) == 0  # stored, so no flag needed again


def test_resume_after_a_langgraph_upgrade_needs_the_same_flag(tmp_path, monkeypatch):
    questions = load_questions(EVAL_SET)
    assert runner.run_batch(tmp_path, questions, max_steps=10) == 4
    recorded = json.loads((tmp_path / "run.json").read_text())["versions"]
    real_version = manifest.version
    monkeypatch.setattr(manifest, "version", lambda name: "9.9.9" if name == "langgraph-checkpoint" else real_version(name))

    with pytest.raises(UsageError, match=r"library versions changed.*langgraph-checkpoint "
                                         rf"{recorded['langgraph-checkpoint']} -> 9\.9\.9.*--accept-code-change"):
        runner.run_batch(tmp_path, questions, resume=True)
    assert "code_change_accepted" not in [r["event"] for r in read_jsonl(tmp_path / "trace.jsonl")]

    assert runner.run_batch(tmp_path, questions, resume=True, accept_code_change=True) == 0
    accepted = [r for r in read_jsonl(tmp_path / "trace.jsonl") if r["event"] == "code_change_accepted"]
    assert accepted[0]["libraries"] == {"langgraph-checkpoint": [recorded["langgraph-checkpoint"], "9.9.9"]}
    assert accepted[0]["was"] == accepted[0]["now"]  # the code itself did not change
    assert json.loads((tmp_path / "run.json").read_text())["versions"]["langgraph-checkpoint"] == "9.9.9"


def test_code_hash_changes_when_a_source_file_changes(tmp_path):
    package = tmp_path / "pkg"
    shutil.copytree(REPO / "ragdemo", package, ignore=shutil.ignore_patterns("__pycache__"))
    before = manifest.code_hash(package)
    assert before == manifest.code_hash(REPO / "ragdemo")
    (package / "tools.py").write_text((package / "tools.py").read_text() + "\n# changed\n")
    assert manifest.code_hash(package) != before


def test_provider_given_on_resume_is_refused_when_it_differs(cli, tmp_path):
    assert cli("run", "--dir", tmp_path, "--max-steps", "10").returncode == 4
    proc = cli("run", "--dir", tmp_path, "--resume", "--provider", "gullible")
    assert proc.returncode == 2
    assert "started with --provider scripted" in proc.stderr
    assert cli("run", "--dir", tmp_path, "--resume", "--provider", "scripted").returncode == 0


def test_run_json_written_before_runs_were_signed_is_refused(cli, tmp_path):
    """An older version wrote run.json without a signature: it cannot be checked, so it is
    not resumed, and nothing is changed."""
    assert cli("run", "--dir", tmp_path, "--max-steps", "10").returncode == 4
    stored = json.loads((tmp_path / "run.json").read_text())
    for name in ("instance", "key_id", "previous_mac", "mac"):
        del stored[name]
    (tmp_path / "run.json").write_text(json.dumps(stored))
    before = (tmp_path / "trace.jsonl").read_bytes()
    proc = cli("run", "--dir", tmp_path, "--resume")
    assert proc.returncode == 2 and "is not signed" in proc.stderr and "start a new run" in proc.stderr
    assert (tmp_path / "trace.jsonl").read_bytes() == before


@pytest.mark.parametrize("edit", ["drop_inputs", "change_corpus_hash", "change_provider"])
def test_an_edited_run_json_is_refused(cli, tmp_path, edit):
    assert cli("run", "--dir", tmp_path, "--max-steps", "10").returncode == 4
    stored = json.loads((tmp_path / "run.json").read_text())
    if edit == "drop_inputs":
        del stored["inputs"]
    elif edit == "change_corpus_hash":
        stored["inputs"]["corpus"] = "0" * SHA256_HEX
    else:
        stored["provider"] = "gullible"
    (tmp_path / "run.json").write_text(json.dumps(stored))
    proc = cli("run", "--dir", tmp_path, "--resume")
    assert proc.returncode == 5 and "does not carry a valid signature" in proc.stderr


def test_accept_code_change_without_resume_is_a_usage_error(cli, tmp_path):
    assert cli("run", "--dir", tmp_path, "--accept-code-change").returncode == 2
