"""Vector search (sqlite-vec), keyword search (FTS5 BM25), and RRF fusion."""

import re
import sqlite3

import sqlite_vec

from rag.config import BM25_TOP_K, FINAL_TOP_K, RRF_K, VECTOR_TOP_K
from rag.korean import tokenize

_ERR_QUERY_RE = re.compile(r"\b(?:err|error|에러|이알)\s*[-_]?\s*(\d{1,3})\b", re.IGNORECASE)

# Sterilization course identifiers. Like error codes, these are exact labels
# whose neighbours carry different parameters: 기구1 is 132℃ and 기구2 is 121℃.
# A ranker has no reason to separate two rows differing by one digit, and
# picking the wrong one hands back a wrong sterilization temperature.
_COURSE_PATTERNS = (
    (re.compile(r"기\s*구\s*1"), "(기구1)"),
    (re.compile(r"기\s*구\s*2"), "(기구2)"),
    (re.compile(r"포\s*1"), "(포1)"),
    (re.compile(r"포\s*2"), "(포2)"),
    (re.compile(r"액\s*체"), "(액체)"),
)

# Course routing only applies to questions about a course's *parameters*. A
# course name on its own is not enough: "액체를 멸균할 때 지켜야 할 수칙은?" is a
# safety question answered on p3, and "액체 멸균 사이클은 어느 버튼으로 설정하나요?"
# is about the control panel. Boosting the p9 parameter row for either one
# spends a context slot on the wrong page.
_CYCLE_PARAM_RE = re.compile(r"온\s*도|시\s*간|건\s*조")

# Any SKS model number that is not this manual's device. Answering a question
# about a different sterilizer from this manual's tables would be a confident
# cross-device error, so the query is flagged for the prompt instead.
# No trailing \b: Korean attaches particles directly to the model number
# ("SKS-700V의 히터 용량"), and since Hangul counts as a word character there is
# no boundary between "V" and "의" for \b to find. Requiring one silently let
# every particle-suffixed model name through.
_MODEL_RE = re.compile(r"(?<![A-Za-z])SKS[\s\-_]*(\d{3,4})\s*V?", re.IGNORECASE)
THIS_MODEL_NUMBER = "500"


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


def cycle_course_search(conn: sqlite3.Connection, query: str) -> list[int]:
    """Look up sterilization-cycle rows by exact course name.

    Only fires when the query names exactly one course; a question comparing
    several ("기구1과 기구2 차이") should go through normal ranking so all the
    relevant rows compete on merit.
    """
    if not _CYCLE_PARAM_RE.search(query):
        return []
    matched = [label for pattern, label in _COURSE_PATTERNS if pattern.search(query)]
    # A comparison ("기구1과 기구2의 차이는?") names several courses; those should
    # compete on merit through normal ranking rather than have one pinned.
    if len(matched) != 1:
        return []
    rows = conn.execute(
        """
        SELECT id FROM chunks
        WHERE content_type = 'table_row' AND page = 9 AND text LIKE ?
        ORDER BY id
        """,
        (f"%| {matched[0]} |%",),
    ).fetchall()
    return [row[0] for row in rows]


def foreign_model(query: str) -> str | None:
    """Return the model number when the query names a different SKS device."""
    for match in _MODEL_RE.finditer(query):
        if match.group(1) != THIS_MODEL_NUMBER:
            return match.group(0)
    return None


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
