"""SQLite schema + connection helpers for manual.db.

manual.db holds three things in one file:
  - chunks: source text + structural metadata (rowid is the shared join key)
  - vec_chunks: sqlite-vec vector index (vec0 virtual table)
  - fts_chunks: FTS5 BM25 keyword index over Korean-normalized tokens

The FTS index deliberately stores a *normalized* token stream rather than the
original text. See rag.korean for why: FTS5's built-in tokenizers cannot match
Korean across particle boundaries, which silently disabled the keyword half of
the hybrid search.
"""

import sqlite3

import sqlite_vec

from rag.config import DB_PATH, EMBED_DIM

SCHEMA_VERSION = 3


def get_connection(db_path=DB_PATH, check_same_thread: bool = True) -> sqlite3.Connection:
    """Open manual.db with the sqlite-vec extension loaded.

    check_same_thread=False is for the webui, which serves each request on its
    own thread and keeps one long-lived connection so that opening the file and
    loading the extension are not repeated per question. Callers that pass it
    must serialize their own queries; rag.webui holds a lock around retrieval.
    """
    conn = sqlite3.connect(db_path, check_same_thread=check_same_thread)
    conn.enable_load_extension(True)
    sqlite_vec.load(conn)
    conn.enable_load_extension(False)
    return conn


def init_schema(conn: sqlite3.Connection, embed_dim: int = EMBED_DIM) -> None:
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS chunks (
            id INTEGER PRIMARY KEY,
            page INTEGER NOT NULL,
            section_no INTEGER,
            section_title TEXT,
            subsection TEXT,
            content_type TEXT NOT NULL,
            breadcrumb TEXT NOT NULL,
            safety_critical INTEGER NOT NULL DEFAULT 0,
            text TEXT NOT NULL
        )
        """
    )
    conn.execute(
        f"""
        CREATE VIRTUAL TABLE IF NOT EXISTS vec_chunks USING vec0(
            embedding float[{embed_dim}]
        )
        """
    )
    # unicode61 over pre-tokenized morphemes: Kiwi has already done the
    # linguistic work, so FTS5 only needs to split on whitespace.
    conn.execute(
        """
        CREATE VIRTUAL TABLE IF NOT EXISTS fts_chunks USING fts5(
            search_text,
            tokenize = 'unicode61'
        )
        """
    )
    conn.execute("CREATE INDEX IF NOT EXISTS idx_chunks_page ON chunks(page)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_chunks_type ON chunks(content_type)")
    conn.commit()


def reset_schema(conn: sqlite3.Connection, embed_dim: int = EMBED_DIM) -> None:
    """Drop and recreate every table, then rebuild.

    ingest.py always rewrites the index from scratch, and `CREATE TABLE IF NOT
    EXISTS` would silently keep an older schema in place -- leaving the new
    metadata columns missing on a database built by a previous version.
    """
    for table in ("fts_chunks", "vec_chunks", "chunks"):
        conn.execute(f"DROP TABLE IF EXISTS {table}")
    conn.commit()
    init_schema(conn, embed_dim)


def insert_chunk(
    conn: sqlite3.Connection,
    chunk_id: int,
    chunk: dict,
    embedding: list[float],
    search_text: str,
) -> None:
    """Insert one chunk into all three tables, keyed by the same rowid."""
    conn.execute(
        """
        INSERT INTO chunks
            (id, page, section_no, section_title, subsection, content_type,
             breadcrumb, safety_critical, text)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            chunk_id,
            chunk["page"],
            chunk["section_no"],
            chunk["section_title"],
            chunk["subsection"],
            chunk["content_type"],
            chunk["breadcrumb"],
            int(chunk["safety_critical"]),
            chunk["text"],
        ),
    )
    conn.execute(
        "INSERT INTO vec_chunks (rowid, embedding) VALUES (?, ?)",
        (chunk_id, sqlite_vec.serialize_float32(embedding)),
    )
    conn.execute(
        "INSERT INTO fts_chunks (rowid, search_text) VALUES (?, ?)",
        (chunk_id, search_text),
    )
