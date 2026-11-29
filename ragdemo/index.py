"""Hashed TF-IDF vectors in NumPy, stored in SQLite, searched by cosine similarity.

Each word is hashed into one of `dim` buckets (CRC32, so the result does not
depend on PYTHONHASHSEED). A chunk vector is log-scaled term frequency times
inverse document frequency, L2-normalised.
"""
import sqlite3
import zlib
from pathlib import Path

import numpy as np

from ragdemo.corpus import Chunk
from ragdemo.text import tokens

DIM = 4096
DEGRADED_DIM = 8


def _counts(text: str, dim: int) -> np.ndarray:
    vector = np.zeros(dim, dtype=np.float64)
    for token in tokens(text):
        vector[zlib.crc32(token.encode()) % dim] += 1.0
    return vector


def _weigh(counts: np.ndarray, idf: np.ndarray) -> np.ndarray:
    vector = np.log1p(counts) * idf
    norm = np.linalg.norm(vector)
    return vector / norm if norm else vector


def build_index(db_path: Path, chunks: list[Chunk], degrade: str | None = None) -> None:
    """Write chunks and vectors to a new SQLite file at `db_path`.

    degrade="retrieval" builds a deliberately bad index (8 buckets, no IDF) so
    the eval gate has a real regression to catch.
    """
    broken = degrade == "retrieval"
    dim = DEGRADED_DIM if broken else DIM
    counts = np.stack([_counts(f"{c.title} {c.heading} {c.text}", dim) for c in chunks])
    if broken:
        idf = np.ones(dim)
    else:
        document_frequency = (counts > 0).sum(axis=0)
        idf = np.log((len(chunks) + 1) / (document_frequency + 1)) + 1.0

    db_path = Path(db_path)
    db_path.unlink(missing_ok=True)
    with sqlite3.connect(db_path) as conn:
        conn.execute("create table meta (dim integer, idf blob)")
        conn.execute("create table chunks (position integer primary key, chunk_id text unique,"
                     " doc_id text, title text, heading text, text text, vector blob)")
        conn.execute("insert into meta values (?, ?)", (dim, idf.tobytes()))
        conn.executemany(
            "insert into chunks values (?, ?, ?, ?, ?, ?, ?)",
            [(i, c.chunk_id, c.doc_id, c.title, c.heading, c.text, _weigh(counts[i], idf).tobytes())
             for i, c in enumerate(chunks)],
        )
    conn.close()


class Index:
    """Read side of the store. Loads the vectors once and keeps them in memory."""

    def __init__(self, db_path: Path):
        with sqlite3.connect(db_path) as conn:
            self.dim, idf = conn.execute("select dim, idf from meta").fetchone()
            rows = conn.execute("select chunk_id, doc_id, title, heading, text, vector"
                                " from chunks order by position").fetchall()
        conn.close()
        self.idf = np.frombuffer(idf, dtype=np.float64)
        self.chunks = [dict(zip(("chunk_id", "doc_id", "title", "heading", "text"), r[:5])) for r in rows]
        self.matrix = np.stack([np.frombuffer(r[5], dtype=np.float64) for r in rows])

    def search(self, query: str, k: int) -> list[dict]:
        """Top `k` chunks, best first. Ties keep corpus order, so results are stable."""
        scores = self.matrix @ _weigh(_counts(query, self.dim), self.idf)
        order = np.argsort(-scores, kind="stable")[:k]
        return [{**self.chunks[i], "score": round(float(scores[i]), 4)} for i in order]
