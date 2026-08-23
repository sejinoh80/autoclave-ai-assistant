"""Latency breakdown over the golden set.

rag.evaluate answers "is it right"; this answers "where did the time go". They
are separate runs on purpose -- the evaluator is allowed to be slow, and a
latency measurement must not be averaged with anything that changes the prompt.

Reported per stage, as median and p90 over the questions:

    embed_query    HTTP round trip to the embedding server (:8081)
    vector_search  sqlite-vec kNN over 108 vectors
    bm25_search    Kiwi tokenization + FTS5 (Kiwi dominates this)
    exact_search   error-code / course-name LIKE lookups
    llm_prefill    request sent -> first content token (prompt processing)
    llm_decode     first content token -> last (generation)

and, when llama-server sends its own timings block, prompt/predicted token
counts with tokens per second. Seconds move with the question; tokens per second
is the number that survives a change of question, so a build-flag or
quantization change should be judged on it.

Usage:
    uv run python -m rag.bench                          # full golden set
    uv run python -m rag.bench --n 10                   # first 10 questions
    uv run python -m rag.bench --category error_code
    uv run python -m rag.bench --out data/bench.json
    RAG_MERGE_TABLE_ROWS=1 uv run python -m rag.bench   # A/B the prompt packing
    RAG_CONCISE_ANSWER=1   uv run python -m rag.bench   # A/B the answer length

Warm-up runs one throwaway question first: the first query of a process pays
for Kiwi's analyzer build and for llama-server processing the system prompt into
an empty KV cache, and folding those into the median would misattribute a
one-time cost to every question.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time

from rag.config import CONCISE_ANSWER, FINAL_TOP_K, MERGE_SIBLING_TABLE_ROWS
from rag.evaluate import load_golden
from rag.pipeline import RAGPipeline
from rag.timing import Timeline

STAGES = (
    "embed_query", "vector_search", "bm25_search", "exact_search",
    "llm_prefill", "llm_decode",
)


def measure(pipeline: RAGPipeline, question: str) -> dict:
    timeline = Timeline()
    started = time.perf_counter()
    _, stream = pipeline.stream_answer_with_sources(question, timeline=timeline)
    answer = "".join(stream)
    record = timeline.as_dict()
    record["question"] = question
    record["answer_chars"] = len(answer)
    record["wall"] = round(time.perf_counter() - started, 3)
    return record


def _quantile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(len(ordered) * q))]


def summarize(records: list[dict]) -> dict:
    out: dict = {"n": len(records), "stages": {}}
    for stage in STAGES:
        values = [r["stages"][stage] for r in records if stage in r["stages"]]
        if values:
            out["stages"][stage] = {
                "median": round(statistics.median(values), 2),
                "p90": round(_quantile(values, 0.9), 2),
                "total_share": 0.0,
            }
    walls = [r["wall"] for r in records]
    out["wall"] = {
        "median": round(statistics.median(walls), 2),
        "p90": round(_quantile(walls, 0.9), 2),
    }
    median_wall = out["wall"]["median"] or 1.0
    for stage in out["stages"]:
        out["stages"][stage]["total_share"] = round(
            out["stages"][stage]["median"] / median_wall, 3
        )

    for key, label in (("prompt", "prompt"), ("predicted", "predicted")):
        counts = [r["server"][f"{key}_n"] for r in records if r.get("server", {}).get(f"{key}_n")]
        rates = [
            r["server"][f"{key}_per_second"]
            for r in records if r.get("server", {}).get(f"{key}_per_second")
        ]
        if counts:
            out[f"{label}_tokens_median"] = round(statistics.median(counts))
        if rates:
            out[f"{label}_tok_per_s_median"] = round(statistics.median(rates), 2)
    return out


def report(summary: dict) -> None:
    print(f"\nquestions: {summary['n']}   FINAL_TOP_K={FINAL_TOP_K}   "
          f"merge_table_rows={MERGE_SIBLING_TABLE_ROWS}   concise={CONCISE_ANSWER}")
    print(f"{'stage':<16}{'median':>9}{'p90':>9}{'share':>8}")
    for stage, stats in summary["stages"].items():
        print(f"{stage:<16}{stats['median']:>8.2f}s{stats['p90']:>8.2f}s"
              f"{stats['total_share']:>7.0%}")
    print(f"{'TOTAL':<16}{summary['wall']['median']:>8.2f}s{summary['wall']['p90']:>8.2f}s")

    prompt_n = summary.get("prompt_tokens_median")
    if prompt_n:
        print(f"\nprompt   {prompt_n:>5} tok   "
              f"{summary.get('prompt_tok_per_s_median', float('nan')):.1f} tok/s")
    predicted_n = summary.get("predicted_tokens_median")
    if predicted_n:
        print(f"answer   {predicted_n:>5} tok   "
              f"{summary.get('predicted_tok_per_s_median', float('nan')):.1f} tok/s")
    if not prompt_n:
        print("\n(llama-server sent no timings block; token rates unavailable — "
              "the stage split above is still client-measured and valid)")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, help="only the first N questions")
    parser.add_argument("--category", help="restrict to one golden-set category")
    parser.add_argument("--out", help="write the per-question records as JSON")
    args = parser.parse_args()

    items = load_golden()
    if args.category:
        items = [i for i in items if i["category"] == args.category]
    if args.n:
        items = items[: args.n]
    if not items:
        raise SystemExit("no questions selected")

    pipeline = RAGPipeline()
    try:
        print("warmup ...", flush=True)
        pipeline.warmup()
        records = []
        for index, item in enumerate(items, start=1):
            record = measure(pipeline, item["question"])
            records.append(record)
            print(f"[{index}/{len(items)}] {record['wall']:6.1f}s  {item['id']}", flush=True)
    finally:
        pipeline.close()

    summary = summarize(records)
    report(summary)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as handle:
            json.dump({"summary": summary, "records": records}, handle,
                      ensure_ascii=False, indent=2)
        print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
