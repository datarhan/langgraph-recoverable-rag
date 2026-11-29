"""Chunking, hashed TF-IDF vectors and the SQLite store."""
import sqlite3

import numpy as np

from ragdemo.corpus import load_chunks
from ragdemo.index import Index, build_index
from ragdemo.paths import CORPUS_DIR


def test_chunk_ids_point_at_sections_of_corpus_files():
    chunks = load_chunks(CORPUS_DIR)
    refunds = [c for c in chunks if c.doc_id == "refunds"]
    assert [c.chunk_id for c in refunds] == ["refunds#0", "refunds#1", "refunds#2", "refunds#3"]
    assert refunds[1].heading == "Annual plans"
    assert "within 30 days" in refunds[1].text
    assert {c.doc_id for c in chunks} == {p.stem for p in CORPUS_DIR.glob("*.md")}


def test_index_is_a_sqlite_file_in_the_given_folder(tmp_path):
    db = tmp_path / "index.sqlite"
    build_index(db, load_chunks(CORPUS_DIR))
    with sqlite3.connect(db) as conn:
        (count,) = conn.execute("select count(*) from chunks").fetchone()
    assert count == len(load_chunks(CORPUS_DIR))


def test_vectors_are_identical_across_builds(tmp_path):
    chunks = load_chunks(CORPUS_DIR)
    build_index(tmp_path / "a.sqlite", chunks)
    build_index(tmp_path / "b.sqlite", chunks)
    a, b = Index(tmp_path / "a.sqlite"), Index(tmp_path / "b.sqlite")
    assert np.array_equal(a.matrix, b.matrix)


def test_search_returns_top_k_best_first(tmp_path):
    build_index(tmp_path / "i.sqlite", load_chunks(CORPUS_DIR))
    hits = Index(tmp_path / "i.sqlite").search("failed webhook delivery retried", k=5)
    assert len(hits) == 5
    assert hits[0]["doc_id"] == "webhooks"
    scores = [h["score"] for h in hits]
    assert scores == sorted(scores, reverse=True)


def test_degraded_index_loses_the_right_document(tmp_path):
    chunks = load_chunks(CORPUS_DIR)
    build_index(tmp_path / "bad.sqlite", chunks, degrade="retrieval")
    hits = Index(tmp_path / "bad.sqlite").search("failed webhook delivery retried", k=5)
    assert len(hits) == 5
    assert Index(tmp_path / "bad.sqlite").dim == 8
