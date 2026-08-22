"""End-to-end retrieval + generation pipeline."""

from collections.abc import Iterator

from rag import db
from rag.config import BM25_TOP_K, DB_PATH, FINAL_TOP_K, RRF_K, VECTOR_TOP_K
from rag.context import pack_contexts
from rag.embedding import EmbeddingModel
from rag.structure import DEVICE_MODEL
from rag.llm_client import LLMClient
from rag.timing import Timeline
from rag.search import (
    bm25_search,
    cycle_course_search,
    error_code_search,
    foreign_model,
    reciprocal_rank_fusion,
    vector_search,
)


class RAGPipeline:
    def __init__(self, db_path=DB_PATH, llm_server_url: str | None = None,
                 check_same_thread: bool = True):
        # llm_server_url lets rag.sweep point the same pipeline at several
        # llama-server instances in turn. Answer accuracy on the golden set
        # shifts by ~5 points with server flags that should be numerically
        # irrelevant (see rag.provenance), so a single server is not enough to
        # decide whether a change helped.
        self._conn = db.get_connection(db_path, check_same_thread=check_same_thread)
        self._embedder = EmbeddingModel()
        self._llm = LLMClient(llm_server_url) if llm_server_url else LLMClient()

    def retrieve(self, query: str, timeline: Timeline | None = None) -> list[dict]:
        # A no-op Timeline when the caller does not want one keeps this method
        # single-path: instrumented and uninstrumented runs execute the same
        # code, so a timing run cannot answer differently from a real one.
        timeline = timeline or Timeline()
        with timeline.stage("embed_query"):
            query_embedding = self._embedder.embed_query(query)
        with timeline.stage("vector_search"):
            vector_ids = vector_search(self._conn, query_embedding, top_k=VECTOR_TOP_K)
        with timeline.stage("bm25_search"):
            bm25_ids = bm25_search(self._conn, query, top_k=BM25_TOP_K)
        with timeline.stage("exact_search"):
            exact_ids = error_code_search(self._conn, query) or cycle_course_search(self._conn, query)

        rank_lists = [vector_ids, bm25_ids]
        weights = [1.0, 1.0]
        if exact_ids:
            # An exact fault-code or course-name hit is ground truth, not
            # another opinion, so it outranks whatever the scorers preferred.
            rank_lists.append(exact_ids)
            weights.append(4.0)

        top_ids = reciprocal_rank_fusion(rank_lists, k=RRF_K, top_n=FINAL_TOP_K, weights=weights)
        if not top_ids:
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
        return self._llm.generate(query, self._contexts(chunks)), chunks

    def answer_without_context(self, query: str) -> str:
        """Baseline answer with no manual.db retrieval, for comparing
        against answer()."""
        return self._llm.generate_direct(query)

    @staticmethod
    def _contexts(chunks: list[dict]) -> list[str]:
        """Chunk texts as the model sees them.

        Only the *prompt* is packed (rag.context): callers still get the
        unmerged chunk list, so the webui source panel and the evaluator's
        page-level grading are unaffected by the packing setting.
        """
        return pack_contexts([c["text"] for c in chunks])

    def stream_answer_with_sources(
        self, query: str, timeline: Timeline | None = None
    ) -> tuple[list[dict], Iterator[str]]:
        """Streaming counterpart to answer_with_sources(): retrieval happens
        eagerly (needed to build the prompt), generation is lazy."""
        refusal = self._cross_device_refusal(query)
        if refusal:
            return [], iter([refusal])
        chunks = self.retrieve(query, timeline=timeline)
        return chunks, self._llm.generate_stream(
            query, self._contexts(chunks), timeline=timeline
        )

    def stream_answer_without_context(
        self, query: str, timeline: Timeline | None = None
    ) -> Iterator[str]:
        return self._llm.generate_direct_stream(query, timeline=timeline)

    # Warmup must not inherit LLM_REQUEST_TIMEOUT (600s). That budget exists for
    # a full answer on the Pi; here it would let a wedged model server hold the
    # webui's startup for ten minutes before the port ever opens. Warmup is
    # best-effort -- if it does not finish quickly, the first real question pays
    # what warmup would have, which is exactly the status quo.
    WARMUP_TIMEOUT = 60.0

    def warmup(self) -> None:
        """Pay the one-time costs before the first user question.

        Three of them, all invisible in steady state and all charged to whoever
        asks first: Kiwi builds its analyzer on first tokenize(), the embedding
        server faults its weights in on first request, and llama-server has no
        KV state for the system prompt until it has processed it once (it is a
        shared prefix, so after this it is reused rather than recomputed).
        """
        from rag.korean import tokenize

        tokenize("멸균온도")
        timeouts = (self._embedder._timeout, self._llm._timeout)
        self._embedder._timeout = self._llm._timeout = self.WARMUP_TIMEOUT
        try:
            for call in (
                lambda: self._embedder.embed_query("멸균온도"),
                # max_tokens=1: this exists to prime the system-prompt prefix,
                # not to produce text.
                lambda: self._llm.generate("준비", [], max_tokens=1),
            ):
                try:
                    call()
                except Exception:  # server not up yet -- warmup is best-effort
                    pass
        finally:
            self._embedder._timeout, self._llm._timeout = timeouts

    def close(self) -> None:
        self._conn.close()
