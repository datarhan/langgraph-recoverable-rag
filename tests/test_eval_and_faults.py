"""Eval harness, the gate, the fault-injection run, and the committed reports."""
import json
import re
import time

from conftest import REPO, read_jsonl


def test_eval_meets_thresholds_and_is_fast(cli, tmp_path):
    start = time.monotonic()
    proc = cli("eval", "--out", tmp_path / "e.json", "--md", tmp_path / "e.md", "--gate")
    assert time.monotonic() - start < 20
    assert proc.returncode == 0, proc.stderr
    report = json.loads((tmp_path / "e.json").read_text())
    summary = report["summary"]
    assert summary["questions"] == 30 and summary["answerable"] == 26
    assert summary["hit_at_5"] >= 0.8 and summary["citation_correctness"] >= 0.8
    assert len(report["questions"]) == 30
    assert "hit@5" in (tmp_path / "e.md").read_text()


def test_two_eval_runs_write_identical_files(cli, tmp_path):
    cli("eval", "--out", tmp_path / "a.json")
    cli("eval", "--out", tmp_path / "b.json")
    assert (tmp_path / "a.json").read_bytes() == (tmp_path / "b.json").read_bytes()


def test_gate_fails_when_retrieval_is_degraded(cli, tmp_path):
    proc = cli("eval", "--gate", "--degrade", "retrieval", "--out", tmp_path / "bad.json")
    assert proc.returncode == 1
    summary = json.loads((tmp_path / "bad.json").read_text())["summary"]
    assert summary["hit_at_5"] < 0.8 and summary["gate_passed"] is False


def test_degrade_without_gate_still_exits_0(cli, tmp_path):
    assert cli("eval", "--degrade", "retrieval", "--out", tmp_path / "bad.json").returncode == 0


def test_committed_eval_report_matches_a_fresh_run(cli, tmp_path):
    cli("eval", "--out", tmp_path / "e.json", "--md", tmp_path / "e.md")
    assert (tmp_path / "e.json").read_text() == (REPO / "reports" / "eval.json").read_text()
    assert (tmp_path / "e.md").read_text() == (REPO / "reports" / "eval.md").read_text()


def test_readme_results_table_matches_the_committed_report():
    summary = json.loads((REPO / "reports" / "eval.json").read_text())["summary"]
    table = re.search(r"<!-- results:start -->(.*?)<!-- results:end -->",
                      (REPO / "README.md").read_text(), re.S).group(1)
    for label, key in [("hit@5", "hit_at_5"), ("Citation correctness", "citation_correctness"),
                       ("Keyword match", "keyword_match"), ("Refusal correctness", "refusal_correctness")]:
        assert f"| {label} | {summary[key]} |" in table


def test_paraphrase_set_runs_and_is_not_gated(cli, tmp_path):
    proc = cli("eval", "--set", REPO / "data" / "paraphrase_set.jsonl", "--out", tmp_path / "p.json")
    assert proc.returncode == 0
    fresh = json.loads((tmp_path / "p.json").read_text())
    assert fresh["summary"]["questions"] == 10
    assert fresh == json.loads((REPO / "reports" / "paraphrase.json").read_text())


def test_fault_run_recovers_from_every_injected_fault(cli, tmp_path):
    out = tmp_path / "f.jsonl"
    proc = cli("faults", "--out", out)
    assert proc.returncode == 0, proc.stderr
    trace = read_jsonl(out)
    names = {row["event"] for row in trace}
    assert {"retry", "fallback", "schema_reject", "repair"} <= names
    assert trace[-1]["event"] == "run_done" and trace[-1]["completed"] == 30

    def of(qid, event):
        return [r for r in trace if r.get("qid") == qid and r["event"] == event]

    assert len(of("q03", "retry")) == 1
    assert len(of("q07", "retry")) == 2 and len(of("q07", "fallback")) == 1
    assert len(of("q11", "schema_reject")) == 1 and len(of("q11", "repair")) == 1
    assert len(of("q15", "schema_reject")) == 1
    assert len(of("q19", "repair")) == 2 and len(of("q19", "fallback")) == 1
    assert of("q02", "retry") == of("q02", "schema_reject") == []


def test_committed_fault_trace_matches_a_fresh_run(cli, tmp_path):
    cli("faults", "--out", tmp_path / "f.jsonl")
    assert (tmp_path / "f.jsonl").read_text() == (REPO / "reports" / "fault_run.jsonl").read_text()


def test_committed_held_out_report_matches_a_fresh_run_and_is_not_gated(cli, tmp_path):
    proc = cli("eval", "--set", REPO / "data" / "held_out.jsonl", "--out", tmp_path / "h.json")
    assert proc.returncode == 0
    fresh = json.loads((tmp_path / "h.json").read_text())
    assert fresh["summary"]["questions"] == 40 and fresh["summary"]["gate_passed"] is False
    assert fresh == json.loads((REPO / "reports" / "held_out.json").read_text())
