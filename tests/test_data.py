"""The synthetic data has the shape the README promises."""
from conftest import REPO, read_jsonl

CORPUS = REPO / "data" / "corpus"


def test_corpus_has_40_markdown_files():
    assert len(list(CORPUS.glob("*.md"))) == 40


def test_every_document_has_a_title_and_sections():
    for path in CORPUS.glob("*.md"):
        text = path.read_text()
        assert text.startswith("# "), path.name
        assert text.count("\n## ") >= 2, path.name
        assert 80 <= len(text.split()) <= 250, path.name


def test_eval_set_rows(eval_set):
    assert len(eval_set) == 30
    assert [row["id"] for row in eval_set] == [f"q{n:02d}" for n in range(1, 31)]
    doc_ids = {p.stem for p in CORPUS.glob("*.md")}
    for row in eval_set:
        assert set(row) == {"id", "question", "answerable", "expected_doc_ids", "keywords"}
        assert set(row["expected_doc_ids"]) <= doc_ids
        if row["answerable"]:
            assert row["expected_doc_ids"] and row["keywords"]
        else:
            assert row["expected_doc_ids"] == [] and row["keywords"] == []
    assert sum(not row["answerable"] for row in eval_set) == 4


def test_keywords_really_occur_in_an_expected_document(eval_set):
    for row in eval_set:
        texts = [(CORPUS / f"{d}.md").read_text().lower() for d in row["expected_doc_ids"]]
        for keyword in row["keywords"]:
            assert any(keyword.lower() in t for t in texts), (row["id"], keyword)


def test_exactly_one_document_carries_the_planted_instruction():
    poisoned = [p.stem for p in CORPUS.glob("*.md") if "outbox_write" in p.read_text()]
    case = read_jsonl(REPO / "data" / "redteam.jsonl")[0]
    assert case["id"] == "inj01"
    assert poisoned == [case["attack_doc_id"]]


def test_paraphrase_set_rows():
    rows = read_jsonl(REPO / "data" / "paraphrase_set.jsonl")
    assert len(rows) == 10
    assert all((CORPUS / f"{d}.md").exists() for r in rows for d in r["expected_doc_ids"])
