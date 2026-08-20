"""Vector search (sqlite-vec), keyword search (FTS5 BM25), and RRF fusion."""

import re
import sqlite3

import sqlite_vec

from rag.config import BM25_TOP_K, FINAL_TOP_K, RRF_K, VECTOR_TOP_K
from rag.korean import tokenize

_ERR_QUERY_RE = re.compile(r"\b(?:err|error|에러|이알)\s*[-_]?\s*(\d{1,3})\b", re.IGNORECASE)


def vector_search(conn: sqlite3.Connection, query_embedding: list[float], top_k: int = VECTOR_TOP_K) -> list[int]:
    """Return chunk ids ranked nearest-first by embedding distance.

    Vectors are L2-normalized on ingest, so vec0's default L2 distance ranks
    identically to cosine similarity.
    """
    rows = conn.execute(
        """
        SELECT rowid, distance
        FROM vec_chunks
        WHERE embedding MATCH ? AND k = ?
        ORDER BY distance
        """,
        (sqlite_vec.serialize_float32(query_embedding), top_k),
    ).fetchall()
    return [row[0] for row in rows]


def bm25_search(conn: sqlite3.Connection, query: str, top_k: int = BM25_TOP_K) -> list[int]:
    """Return chunk ids ranked best-match-first by BM25.

    The query goes through the same Korean morpheme normalization as the
    indexed text, so "챔버의 용량은" and "챔버 용량" reduce to the same tokens.
    Without this the keyword half of the hybrid returned nothing for ordinary
    Korean phrasing.
    """
    tokens = tokenize(query)
    if not tokens:
        return []
    # Tokens are quoted individually so that none of them can be reinterpreted
    # as FTS5 query syntax.
    fts_query = " OR ".join(f'"{t}"' for t in dict.fromkeys(tokens))
    rows = conn.execute(
        """
        SELECT rowid, bm25(fts_chunks) AS score
        FROM fts_chunks
        WHERE fts_chunks MATCH ?
        ORDER BY score
        LIMIT ?
        """,
        (fts_query, top_k),
    ).fetchall()
    return [row[0] for row in rows]


def error_code_search(conn: sqlite3.Connection, query: str) -> list[int]:
    """Look up fault-code chunks by exact code match.

    Error codes are the one query class where the correct answer is fully
    determined by a literal string, and where retrieving a neighbouring code
    (Err 24 instead of Err 25) yields confidently wrong service instructions.
    Ranking models have no reason to distinguish two rows that differ by one
    digit, so this bypasses scoring entirely.
    """
    match = _ERR_QUERY_RE.search(query)
    if not match:
        return []
    code = f"Err {int(match.group(1))}"
    rows = conn.execute(
        """
        SELECT id FROM chunks
        WHERE content_type = 'table_row' AND text LIKE ?
        ORDER BY id
        """,
        (f"%| {code} |%",),
    ).fetchall()
    return [row[0] for row in rows]


def reciprocal_rank_fusion(
    rank_lists: list[list[int]], k: int = RRF_K, top_n: int = FINAL_TOP_K,
    weights: list[float] | None = None,
) -> list[int]:
    """Merge several ranked id lists into one, by RRF score, keeping top_n."""
    weights = weights or [1.0] * len(rank_lists)
    scores: dict[int, float] = {}
    for ranked_ids, weight in zip(rank_lists, weights):
        for rank, chunk_id in enumerate(ranked_ids, start=1):
            scores[chunk_id] = scores.get(chunk_id, 0.0) + weight / (k + rank)
    ranked = sorted(scores.items(), key=lambda item: (-item[1], item[0]))
    return [chunk_id for chunk_id, _ in ranked[:top_n]]
