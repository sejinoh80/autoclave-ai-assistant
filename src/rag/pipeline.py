"""End-to-end retrieval + generation pipeline."""

import time
from collections.abc import Iterator

from rag import db
from rag.config import BM25_TOP_K, DB_PATH, FINAL_TOP_K, RRF_K, VECTOR_TOP_K
from rag.embedding import EmbeddingModel
from rag.structure import DEVICE_MODEL
from rag.llm_client import LLMClient
from rag.search import (
    bm25_search,
    cycle_course_search,
    error_code_search,
    foreign_model,
    reciprocal_rank_fusion,
    vector_search,
)


class RAGPipeline:
    def __init__(self, db_path=DB_PATH, llm_server_url: str | None = None):
        # llm_server_url lets rag.sweep point the same pipeline at several
        # llama-server instances in turn. Answer accuracy on the golden set
        # shifts by ~5 points with server flags that should be numerically
        # irrelevant (see rag.provenance), so a single server is not enough to
        # decide whether a change helped.
        self._conn = db.get_connection(db_path)
        self._embedder = EmbeddingModel()
        self._llm = LLMClient(llm_server_url) if llm_server_url else LLMClient()

    def retrieve(self, query: str, stats: dict | None = None) -> list[dict]:
        """Retrieve the top chunks; optionally record how long each half took.

        The two halves fail for unrelated reasons and are worth separating:
        embedding is one HTTP round trip to the embedding server (remote when
        the webui runs off-device), while the searches are local sqlite work.
        A single retrieval number cannot tell a slow network from a slow index.
        """
        embed_started = time.perf_counter()
        query_embedding = self._embedder.embed_query(query)
        search_started = time.perf_counter()
        vector_ids = vector_search(self._conn, query_embedding, top_k=VECTOR_TOP_K)
        bm25_ids = bm25_search(self._conn, query, top_k=BM25_TOP_K)
        exact_ids = error_code_search(self._conn, query) or cycle_course_search(self._conn, query)

        rank_lists = [vector_ids, bm25_ids]
        weights = [1.0, 1.0]
        if exact_ids:
            # An exact fault-code or course-name hit is ground truth, not
            # another opinion, so it outranks whatever the scorers preferred.
            rank_lists.append(exact_ids)
            weights.append(4.0)

        top_ids = reciprocal_rank_fusion(rank_lists, k=RRF_K, top_n=FINAL_TOP_K, weights=weights)

        def record() -> None:
            if stats is not None:
                stats["embed"] = search_started - embed_started
                stats["search"] = time.perf_counter() - search_started

        if not top_ids:
            record()
            return []

        placeholders = ",".join("?" * len(top_ids))
        rows = self._conn.execute(
            f"""SELECT id, page, section_no, section_title, subsection,
                       content_type, safety_critical, text
                FROM chunks WHERE id IN ({placeholders})""",
            top_ids,
        ).fetchall()
        by_id = {
            row[0]: {
                "id": row[0],
                "page": row[1],
                "section_no": row[2],
                "section_title": row[3],
                "subsection": row[4],
                "content_type": row[5],
                "safety_critical": bool(row[6]),
                "text": row[7],
            }
            for row in rows
        }
        record()
        return [by_id[i] for i in top_ids if i in by_id]

    def answer(self, query: str) -> str:
        answer, _ = self.answer_with_sources(query)
        return answer

    @staticmethod
    def _cross_device_refusal(query: str) -> str | None:
        """Refuse questions about a different sterilizer, without asking the model.

        Passing this to the model as a warning was not enough: it detected
        SKS-1000V correctly and answered "50 리터" from this manual's spec table
        anyway. Whether a query names another device is exact string matching,
        and answering it from these tables is never right, so the decision does
        not belong to a sampler.
        """
        other = foreign_model(query)
        if not other:
            return None
        return (
            f"본 설명서는 {DEVICE_MODEL} 전용이며, 질문에 포함된 '{other}'에 대한 "
            f"정보는 담고 있지 않습니다. {DEVICE_MODEL}의 사양을 다른 모델에 적용하면 "
            "안 됩니다. 해당 모델은 제조사(에스케이에스메디칼, 032-818-0992)로 "
            "문의하시기 바랍니다."
        )

    def answer_with_sources(self, query: str) -> tuple[str, list[dict]]:
        """Like answer(), but also returns the retrieved chunks (so callers
        don't have to retrieve twice to show sources)."""
        refusal = self._cross_device_refusal(query)
        if refusal:
            # No sources are returned: this manual's chunks are not evidence
            # about another device, and showing them as such invites the reader
            # to make exactly the substitution the refusal warns against.
            return refusal, []
        chunks = self.retrieve(query)
        contexts = [c["text"] for c in chunks]
        return self._llm.generate(query, contexts), chunks

    def answer_without_context(self, query: str) -> str:
        """Baseline answer with no manual.db retrieval, for comparing
        against answer()."""
        return self._llm.generate_direct(query)

    def stream_answer_with_sources(self, query: str,
                                   stats: dict | None = None) -> tuple[list[dict], Iterator[str]]:
        """Streaming counterpart to answer_with_sources(): retrieval happens
        eagerly (needed to build the prompt), generation is lazy.

        `stats` collects phase timings for callers that report them. Note the
        split matches that laziness: retrieval timings are filled in before
        this returns, generation timings only once the iterator is drained.
        """
        refusal = self._cross_device_refusal(query)
        if refusal:
            # A refusal never reaches either server. Flag it rather than let
            # the caller infer it from missing numbers: draining this iterator
            # takes no time at all, so a caller timing it would otherwise
            # report a prefill and a decode of zero -- which reads as an
            # extremely fast model rather than as no model at all.
            if stats is not None:
                stats["llm_skipped"] = True
            return [], iter([refusal])
        chunks = self.retrieve(query, stats=stats)
        contexts = [c["text"] for c in chunks]
        return chunks, self._llm.generate_stream(query, contexts, stats=stats)

    def stream_answer_without_context(self, query: str,
                                      stats: dict | None = None) -> Iterator[str]:
        return self._llm.generate_direct_stream(query, stats=stats)

    def close(self) -> None:
        self._conn.close()
