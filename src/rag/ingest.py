"""Build manual.db from the source PDF: extract -> chunk -> embed -> index.

Usage:
    uv run python -m rag.ingest
    uv run python -m rag.ingest --pdf data/500V-manual.pdf --db data/manual.db
"""

import argparse

from tqdm import tqdm

from rag import db
from rag.chunking import chunk_pdf
from rag.config import DB_PATH, PDF_PATH
from rag.embedding import EmbeddingModel
from rag.korean import to_search_text

BATCH_SIZE = 16


def main(pdf_path=PDF_PATH, db_path=DB_PATH) -> None:
    chunks = chunk_pdf(pdf_path)
    by_type: dict[str, int] = {}
    for chunk in chunks:
        by_type[chunk["content_type"]] = by_type.get(chunk["content_type"], 0) + 1
    print(f"{len(chunks)} chunks " + ", ".join(f"{k}={v}" for k, v in sorted(by_type.items())))

    embedder = EmbeddingModel()
    conn = db.get_connection(db_path)
    db.reset_schema(conn)

    chunk_id = 1
    for i in tqdm(range(0, len(chunks), BATCH_SIZE)):
        batch = chunks[i : i + BATCH_SIZE]
        embeddings = embedder.embed_documents([c["text"] for c in batch])
        for chunk, embedding in zip(batch, embeddings):
            db.insert_chunk(conn, chunk_id, chunk, embedding, to_search_text(chunk["text"]))
            chunk_id += 1
        conn.commit()

    conn.close()
    print(f"wrote {chunk_id - 1} chunks to {db_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--pdf", type=str, default=str(PDF_PATH))
    parser.add_argument("--db", type=str, default=str(DB_PATH))
    args = parser.parse_args()
    main(pdf_path=args.pdf, db_path=args.db)
