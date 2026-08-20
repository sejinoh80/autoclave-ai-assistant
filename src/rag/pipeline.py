"""End-to-end retrieval + generation pipeline."""

from collections.abc import Iterator

from rag import db
from rag.config import BM25_TOP_K, DB_PATH, FINAL_TOP_K, RRF_K, VECTOR_TOP_K
from rag.embedding import EmbeddingModel
from rag.llm_client import LLMClient
from rag.search import bm25_search, error_code_search, reciprocal_rank_fusion, vector_search


class RAGPipeline:
    def __init__(self, db_path=DB_PATH):
        self._conn = db.get_connection(db_path)
        self._embedder = EmbeddingModel()
        self._llm = LLMClient()

    def retrieve(self, query: str) -> list[dict]:
        query_embedding = self._embedder.embed_query(query)
        vector_ids = vector_search(self._conn, query_embedding, top_k=VECTOR_TOP_K)
        bm25_ids = bm25_search(self._conn, query, top_k=BM25_TOP_K)
        exact_ids = error_code_search(self._conn, query)

        rank_lists = [vector_ids, bm25_ids]
        weights = [1.0, 1.0]
        if exact_ids:
            # An exact fault-code hit is ground truth, not another opinion, so
            # it outranks whatever the scorers preferred.
            rank_lists.append(exact_ids)
            weights.append(4.0)

        top_ids = reciprocal_rank_fusion(rank_lists, k=RRF_K, top_n=FINAL_TOP_K, weights=weights)
        if not top_ids:
            return []

        placeholders = ",".join("?" * len(top_ids))
        rows = self._conn.execute(
            f"""SELECT id, page, section_no, section_title, content_type,
                       safety_critical, text
                FROM chunks WHERE id IN ({placeholders})""",
            top_ids,
        ).fetchall()
        by_id = {
            row[0]: {
                "id": row[0],
                "page": row[1],
                "section_no": row[2],
                "section_title": row[3],
                "content_type": row[4],
                "safety_critical": bool(row[5]),
                "text": row[6],
            }
            for row in rows
        }
        return [by_id[i] for i in top_ids if i in by_id]

    def answer(self, query: str) -> str:
        answer, _ = self.answer_with_sources(query)
        return answer

    def answer_with_sources(self, query: str) -> tuple[str, list[dict]]:
        """Like answer(), but also returns the retrieved chunks (so callers
        don't have to retrieve twice to show sources)."""
        chunks = self.retrieve(query)
        contexts = [c["text"] for c in chunks]
        return self._llm.generate(query, contexts), chunks

    def answer_without_context(self, query: str) -> str:
        """Baseline answer with no manual.db retrieval, for comparing
        against answer()."""
        return self._llm.generate_direct(query)

    def stream_answer_with_sources(self, query: str) -> tuple[list[dict], Iterator[str]]:
        """Streaming counterpart to answer_with_sources(): retrieval happens
        eagerly (needed to build the prompt), generation is lazy."""
        chunks = self.retrieve(query)
        contexts = [c["text"] for c in chunks]
        return chunks, self._llm.generate_stream(query, contexts)

    def stream_answer_without_context(self, query: str) -> Iterator[str]:
        return self._llm.generate_direct_stream(query)

    def close(self) -> None:
        self._conn.close()
