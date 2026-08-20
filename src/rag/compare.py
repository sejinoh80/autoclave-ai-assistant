"""Compare retrieval-augmented vs. plain LLM answers for the same query.

Usage:
    uv run python -m rag.compare "질문 내용"
"""

import argparse

from rag.pipeline import RAGPipeline


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("query", help="question to ask both with and without manual.db retrieval")
    args = parser.parse_args()

    pipeline = RAGPipeline()
    try:
        rag_answer, chunks = pipeline.answer_with_sources(args.query)

        print(f"Query: {args.query}")
        print(f"\nRetrieved {len(chunks)} chunk(s) from manual.db:")
        for c in chunks:
            preview = c["text"].replace("\n", " ")[:80]
            where = f"{c['section_no']}. {c['section_title']}" if c["section_no"] else "-"
            print(f"  - [id={c['id']} p.{c['page']} | {where} | {c['content_type']}] {preview}...")

        print("\n" + "=" * 60)
        print("WITH manual.db retrieval (RAG)")
        print("=" * 60)
        print(rag_answer)

        print("\n" + "=" * 60)
        print("WITHOUT retrieval (plain LLM)")
        print("=" * 60)
        print(pipeline.answer_without_context(args.query))
    finally:
        pipeline.close()


if __name__ == "__main__":
    main()
