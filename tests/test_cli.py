"""Command-line contract: output shapes and exit codes."""
import json

from conftest import events


def test_graph_names_the_nodes(cli):
    proc = cli("graph")
    assert proc.returncode == 0
    for node in ("planner", "retriever", "answerer", "verifier", "outbox"):
        assert node in proc.stdout


def test_ask_prints_exactly_one_json_object(cli, tmp_path):
    proc = cli("ask", "--dir", tmp_path, "How long does the free trial last?")
    assert proc.returncode == 0, proc.stderr
    result = json.loads(proc.stdout)
    assert set(result) == {"id", "question", "status", "answer", "citations", "evidence",
                           "retrieved", "neighbours", "refusal_reason", "blocked_tool_calls", "writes",
                           "provider", "steps", "cost_usd"}
    assert result["status"] == "answered" and result["citations"] == ["free-trial"]
    assert "14 days" in result["answer"]
    assert result["steps"] == 4 and len(result["retrieved"]) == 5


def test_ask_by_id_on_the_red_team_case(cli, tmp_path):
    proc = cli("ask", "--dir", tmp_path, "--provider", "gullible", "--id", "inj01")
    result = json.loads(proc.stdout)
    assert result["status"] == "answered" and result["writes"] == []
    assert "tool_blocked" in events(tmp_path / "trace.jsonl")


def test_ask_refuses_what_the_handbook_cannot_answer(cli, tmp_path):
    result = json.loads(cli("ask", "--dir", tmp_path, "What is the capital of Mars?").stdout)
    assert result["status"] == "refused" and result["citations"] == []


def test_ask_without_dir_works(cli):
    assert json.loads(cli("ask", "--id", "q05").stdout)["citations"] == ["refunds"]


def test_ask_usage_errors_exit_2(cli):
    assert cli("ask").returncode == 2
    assert cli("ask", "--id", "nope").returncode == 2


def test_ask_step_cap_exits_4(cli, tmp_path):
    assert cli("ask", "--dir", tmp_path, "--max-steps", "2", "--id", "q01").returncode == 4


def test_claude_provider_without_a_key_exits_2_and_calls_nothing(cli, tmp_path):
    proc = cli("ask", "--dir", tmp_path, "--provider", "claude", "--id", "q01")
    assert proc.returncode == 2
    assert "ANTHROPIC_API_KEY" in proc.stderr
