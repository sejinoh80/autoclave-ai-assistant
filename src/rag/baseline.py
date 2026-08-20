"""Frozen copy of the original pipeline, kept only for before/after evaluation.

This reproduces the first-iteration behaviour exactly -- 500-character
chunking, `porter unicode61` FTS tokenization, top-2 context, and the original
English system prompt -- reading the snapshot database at
data/manual_baseline.db. It is not part of the serving path; it exists so the
golden-set numbers reflect a real measured comparison rather than a
recollection of how the old system behaved.
"""

from __future__ import annotations

import re
import sqlite3
from pathlib import Path

import sqlite_vec

from rag import db
from rag.config import BASELINE_DB_PATH
from rag.embedding import EmbeddingModel
from rag.llm_client import LLMClient

BASELINE_VECTOR_TOP_K = 8
BASELINE_BM25_TOP_K = 8
BASELINE_RRF_K = 60
BASELINE_FINAL_TOP_K = 2

BASELINE_SYSTEM_PROMPT = (
    "You are a helpful assistant that answers questions using only the "
    "provided context. If the answer is not in the context, say you don't know."
)

_TOKEN_RE = re.compile(r"\w+", re.UNICODE)


def _bm25(conn: sqlite3.Connection, query: str, top_k: int) -> list[int]:
    tokens = _TOKEN_RE.findall(query)
    if not tokens:
        return []
    fts_query = " OR ".join(f'"{t}"' for t in tokens)
    rows = conn.execute(
        "SELECT rowid, bm25(fts_chunks) AS score FROM fts_chunks "
        "WHERE fts_chunks MATCH ? ORDER BY score LIMIT ?",
        (fts_query, top_k),
    ).fetchall()
    return [r[0] for r in rows]


def _vector(conn: sqlite3.Connection, embedding: list[float], top_k: int) -> list[int]:
    rows = conn.execute(
        "SELECT rowid, distance FROM vec_chunks WHERE embedding MATCH ? AND k = ? "
        "ORDER BY distance",
        (sqlite_vec.serialize_float32(embedding), top_k),
    ).fetchall()
    return [r[0] for r in rows]


def _rrf(rank_lists: list[list[int]], k: int, top_n: int) -> list[int]:
    scores: dict[int, float] = {}
    for ranked in rank_lists:
        for rank, cid in enumerate(ranked, start=1):
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (k + rank)
    return [c for c, _ in sorted(scores.items(), key=lambda i: -i[1])[:top_n]]


class BaselinePipeline:
    def __init__(self, db_path=BASELINE_DB_PATH):
        if not Path(db_path).exists():
            raise FileNotFoundError(
                f"baseline index not found at {db_path}. It is a snapshot of the "
                "first-iteration database and cannot be regenerated from the "
                "current code; restore it from backup or run rag.evaluate "
                "without --compare."
            )
        self._conn = db.get_connection(db_path)
        self._embedder = EmbeddingModel()
        self._llm = LLMClient()

    def retrieve(self, query: str) -> list[dict]:
        embedding = self._embedder.embed_query(query)
        ids = _rrf(
            [
                _vector(self._conn, embedding, BASELINE_VECTOR_TOP_K),
                _bm25(self._conn, query, BASELINE_BM25_TOP_K),
            ],
            BASELINE_RRF_K,
            BASELINE_FINAL_TOP_K,
        )
        if not ids:
            return []
        placeholders = ",".join("?" * len(ids))
        rows = self._conn.execute(
            f"SELECT id, page, text FROM chunks WHERE id IN ({placeholders})", ids
        ).fetchall()
        by_id = {r[0]: {"id": r[0], "page": r[1], "text": r[2]} for r in rows}
        return [by_id[i] for i in ids if i in by_id]

    def answer_with_sources(self, query: str) -> tuple[str, list[dict]]:
        chunks = self.retrieve(query)
        block = "\n\n".join(f"[{i + 1}] {c['text']}" for i, c in enumerate(chunks))
        prompt = f"Context:\n{block}\n\nQuestion: {query}"
        return self._llm._chat(BASELINE_SYSTEM_PROMPT, prompt, 512), chunks

    def close(self) -> None:
        self._conn.close()
