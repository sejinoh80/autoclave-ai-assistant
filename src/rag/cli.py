"""Interactive query CLI.

Usage:
    uv run python -m rag.cli                 # interactive mode
    uv run python -m rag.cli "질문 내용"        # one-shot mode
"""

import argparse

from rag.pipeline import RAGPipeline


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("query", nargs="?", help="one-shot question; omit for interactive mode")
    args = parser.parse_args()

    pipeline = RAGPipeline()
    try:
        if args.query:
            print(pipeline.answer(args.query))
            return

        print("RAG ready. Ctrl-C to exit.")
        while True:
            query = input("\n> ").strip()
            if not query:
                continue
            print(pipeline.answer(query))
    except KeyboardInterrupt:
        pass
    finally:
        pipeline.close()


if __name__ == "__main__":
    main()
