"""Hybrid hashed TF-IDF vectors in NumPy, stored in SQLite, searched by cosine similarity.

Two vectors per chunk, each `dim` buckets wide, hashed with CRC32 so the result
does not depend on PYTHONHASHSEED:

- words: stemmed words, log term frequency times inverse document frequency;
- trigrams: character trigrams of each word, same weighting. They let "refunded"
  meet "refund" and survive typos, which whole-word matching cannot.

The score is WORD_WEIGHT * word cosine + TRIGRAM_WEIGHT * trigram cosine. The
weights were fixed before any eval was run and have not been tuned.
"""
import os
import shutil
import sqlite3
import zlib
from pathlib import Path

import numpy as np

from ragdemo.corpus import Chunk
from ragdemo.errors import StorageFailed
from ragdemo.text import tokens, words

DIM = 4096
DEGRADED_DIM = 8
WORD_WEIGHT, TRIGRAM_WEIGHT = 0.7, 0.3
EXPANSION_WEIGHT = 0.5  # a glossary alternative counts half as much as the user's own word
SPACE_MARGIN = 1 << 20  # asked for on top of the estimate below: SQLite's journal and pages


def _bucket(feature: str, dim: int) -> int:
    return zlib.crc32(feature.encode()) % dim


def _word_counts(text: str, dim: int) -> np.ndarray:
    vector = np.zeros(dim)
    for token in tokens(text):
        vector[_bucket(token, dim)] += 1.0
    return vector


def _trigram_counts(text: str, dim: int) -> np.ndarray:
    vector = np.zeros(dim)
    for word in words(text):
        padded = f"^{word}$"
        for start in range(len(padded) - 2):
            vector[_bucket(padded[start:start + 3], dim)] += 1.0
    return vector


def _weigh(counts: np.ndarray, idf: np.ndarray) -> np.ndarray:
    vector = np.log1p(counts) * idf
    norm = np.linalg.norm(vector)
    return vector / norm if norm else vector


def _idf(counts: np.ndarray, broken: bool) -> np.ndarray:
    if broken:
        return np.ones(counts.shape[1])
    document_frequency = (counts > 0).sum(axis=0)
    return np.log((counts.shape[0] + 1) / (document_frequency + 1)) + 1.0


def build_index(db_path: Path, chunks: list[Chunk], degrade: str | None = None) -> None:
    """Write chunks, vectors and the vocabulary to a new SQLite file at `db_path`.

    degrade="retrieval" builds a deliberately bad index (8 buckets, no IDF) so
    the eval gate has a real regression to catch.
    """
    broken = degrade == "retrieval"
    dim = DEGRADED_DIM if broken else DIM
    require_space(Path(db_path).parent, chunks, degrade)
    texts = [f"{c.title} {c.heading} {c.text}" for c in chunks]
    word_counts = np.stack([_word_counts(t, dim) for t in texts])
    trigram_counts = np.stack([_trigram_counts(t, dim) for t in texts])
    word_idf, trigram_idf = _idf(word_counts, broken), _idf(trigram_counts, broken)
    vocabulary = sorted({token for text in texts for token in tokens(text)})

    # Built next to the target and moved into place in one step: a build that fails or is
    # killed leaves the previous index untouched, and a reader never sees half a file.
    db_path = Path(db_path)
    building = db_path.with_name(f"{db_path.name}.building-{os.getpid()}")
    building.unlink(missing_ok=True)
    try:
        conn = sqlite3.connect(building)
        try:
            with conn:
                conn.execute("create table meta (dim integer, word_idf blob, trigram_idf blob)")
                conn.execute("create table vocabulary (token text primary key)")
                conn.execute("create table chunks (position integer primary key, chunk_id text unique,"
                             " doc_id text, title text, heading text, text text,"
                             " word_vector blob, trigram_vector blob)")
                conn.execute("insert into meta values (?, ?, ?)",
                             (dim, word_idf.tobytes(), trigram_idf.tobytes()))
                conn.executemany("insert into vocabulary values (?)", [(token,) for token in vocabulary])
                conn.executemany(
                    "insert into chunks values (?, ?, ?, ?, ?, ?, ?, ?)",
                    [(i, c.chunk_id, c.doc_id, c.title, c.heading, c.text,
                      _weigh(word_counts[i], word_idf).tobytes(),
                      _weigh(trigram_counts[i], trigram_idf).tobytes())
                     for i, c in enumerate(chunks)],
                )
        finally:
            conn.close()
        os.replace(building, db_path)
    finally:
        building.unlink(missing_ok=True)


def bytes_needed(chunks: list[Chunk], degrade: str | None = None) -> int:
    """Disk space the index of `chunks` takes, estimated from above: two float64 vectors per
    chunk, the text and the vocabulary, plus 5% for SQLite's pages and SPACE_MARGIN. (For the
    handbook: about 12 MB, for a file of 10.6 MB.)"""
    dim = DEGRADED_DIM if degrade == "retrieval" else DIM
    text = sum(len(f"{c.chunk_id}{c.doc_id}{c.title}{c.heading}{c.text}".encode()) for c in chunks)
    vocabulary = {token for c in chunks for token in tokens(f"{c.title} {c.heading} {c.text}")}
    raw = 2 * (len(chunks) + 1) * dim * 8 + text + sum(len(token.encode()) for token in vocabulary)
    return int(raw * 1.05) + SPACE_MARGIN


def require_space(folder: Path, chunks: list[Chunk], degrade: str | None = None) -> None:
    """Raise StorageFailed, before anything is written, when the disk holding `folder` has
    less free space than the index needs. The old index stays in place until the new one is
    whole, so the space is needed on top of it."""
    needed, free = bytes_needed(chunks, degrade), shutil.disk_usage(folder).free
    if free < needed:
        raise StorageFailed(f"there is not enough free space on the disk of {folder} for the search index: "
                            f"it needs about {needed / 1e6:.1f} MB and {free / 1e6:.1f} MB are free")


class Index:
    """Read side of the store. Loads the vectors once and keeps them in memory."""

    def __init__(self, db_path: Path):
        with sqlite3.connect(db_path) as conn:
            self.dim, word_idf, trigram_idf = conn.execute("select * from meta").fetchone()
            self.vocabulary = {row[0] for row in conn.execute("select token from vocabulary")}
            rows = conn.execute("select chunk_id, doc_id, title, heading, text, word_vector,"
                                " trigram_vector from chunks order by position").fetchall()
        conn.close()
        self.word_idf = np.frombuffer(word_idf)
        self.trigram_idf = np.frombuffer(trigram_idf)
        self.chunks = [dict(zip(("chunk_id", "doc_id", "title", "heading", "text"), r[:5])) for r in rows]
        self.matrix = np.stack([np.frombuffer(r[5]) for r in rows])
        self.trigram_matrix = np.stack([np.frombuffer(r[6]) for r in rows])

    def search(self, query: str, k: int, expand: list[str] = ()) -> list[dict]:
        """Top `k` chunks, best first. `expand` holds alternative wordings of the query's
        terms; they count at EXPANSION_WEIGHT. Ties keep corpus order, so results are stable."""
        extra = " ".join(expand)
        word_query = _word_counts(query, self.dim) + EXPANSION_WEIGHT * _word_counts(extra, self.dim)
        trigram_query = (_trigram_counts(query, self.dim)
                         + EXPANSION_WEIGHT * _trigram_counts(extra, self.dim))
        scores = (WORD_WEIGHT * (self.matrix @ _weigh(word_query, self.word_idf))
                  + TRIGRAM_WEIGHT * (self.trigram_matrix @ _weigh(trigram_query, self.trigram_idf)))
        order = np.argsort(-scores, kind="stable")[:k]
        return [{**self.chunks[i], "score": round(float(scores[i]), 4)} for i in order]

    def neighbours(self, hits: list[dict]) -> list[dict]:
        """The other sections of the documents that `hits` come from, in handbook order.
        The best-matching section of a page is often next to the one that holds the answer."""
        docs = list(dict.fromkeys(hit["doc_id"] for hit in hits))
        taken = {hit["chunk_id"] for hit in hits}
        return [{**chunk, "score": 0.0} for doc in docs for chunk in self.chunks
                if chunk["doc_id"] == doc and chunk["chunk_id"] not in taken]

    def unknown_terms(self, concepts) -> list[str]:
        """Concepts of a question that the handbook has no word for, in any wording the
        glossary knows. A strong hint that the question is about something else."""
        return [concept.term for concept in concepts
                if not any(set(gram) <= self.vocabulary for gram in concept.alternatives)]
