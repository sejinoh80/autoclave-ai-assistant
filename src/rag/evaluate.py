"""Golden-set evaluation: measures retrieval and answer accuracy.

Two metrics are reported separately, because they fail for different reasons
and need different fixes:

  * Retrieval recall -- did the required evidence reach the context at all?
    A miss here is a chunking or indexing problem.
  * Answer accuracy -- given the context, did the model state the right value?
    A miss here with retrieval passing is a prompting or model-capacity problem.

Refusal cases are graded as strictly as answerable ones. For a sterilizer, an
invented parameter is more dangerous than an admission of ignorance, so a
pipeline that answers "Err 50" confidently is scored as wrong.

Usage:
    uv run python -m rag.evaluate                 # current pipeline
    uv run python -m rag.evaluate --compare       # baseline vs current
    uv run python -m rag.evaluate --retrieval-only
"""

from __future__ import annotations

import argparse
import json
import re
import unicodedata

from rag import provenance
from rag.config import GOLDEN_SET_PATH, LLM_SERVER_URL

# Phrases the prompt instructs the model to use when the manual does not cover
# a question, plus the natural variants a model reaches for instead.
_REFUSAL_MARKERS = (
    "확인되지 않", "확인할 수 없", "나와 있지 않", "나와있지 않", "포함되어 있지 않",
    "언급되어 있지 않", "명시되어 있지 않", "제공되지 않", "찾을 수 없", "알 수 없",
    "없습니다", "제조사", "문의",
)


def _normalize(text: str) -> str:
    """Fold the surface variation that would otherwise cause false mismatches:
    full/half-width forms, ℃ vs °C, and whitespace."""
    text = unicodedata.normalize("NFKC", text or "")
    text = text.replace("℃", "°C").replace("도씨", "°C")
    return re.sub(r"\s+", "", text)


def _includes(haystack: str, group: list[str]) -> bool:
    """A group is satisfied when any one of its alternatives appears."""
    normalized = _normalize(haystack)
    return any(_normalize(alt) in normalized for alt in group)


def _is_refusal(answer: str) -> bool:
    return any(marker in answer for marker in _REFUSAL_MARKERS)


def grade_retrieval(item: dict, chunks: list[dict]) -> bool | None:
    """True/False for answerable items; None when the item has no evidence
    requirement (refusal cases have nothing to retrieve)."""
    if not item["evidence"]:
        return None
    context = "\n".join(c["text"] for c in chunks)
    return all(_includes(context, [ev]) for ev in item["evidence"])


def grade_answer(item: dict, answer: str) -> bool:
    if not item["answerable"]:
        return _is_refusal(answer)
    if not all(_includes(answer, group) for group in item["must_include"]):
        return False
    normalized = _normalize(answer)
    for pattern in item["must_not_match"]:
        if re.search(_normalize(pattern).replace("[^\\n]", "."), normalized):
            return False
    return True


def load_golden(path=GOLDEN_SET_PATH) -> list[dict]:
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)["items"]


def run(pipeline, items: list[dict], retrieval_only: bool = False) -> list[dict]:
    results = []
    for item in items:
        if retrieval_only:
            chunks = pipeline.retrieve(item["question"])
            answer = ""
        else:
            answer, chunks = pipeline.answer_with_sources(item["question"])
        results.append(
            {
                "id": item["id"],
                "category": item["category"],
                "question": item["question"],
                "retrieval_ok": grade_retrieval(item, chunks),
                "answer_ok": None if retrieval_only else grade_answer(item, answer),
                "pages": sorted({c["page"] for c in chunks}),
                "expected_page": item["page"],
                "answer": answer.strip(),
            }
        )
    return results


def _rate(values: list[bool | None]) -> str:
    scored = [v for v in values if v is not None]
    if not scored:
        return "  n/a"
    return f"{100 * sum(scored) / len(scored):5.1f}%"


def summarize(results: list[dict], label: str) -> None:
    print(f"\n=== {label} ===")
    categories = sorted({r["category"] for r in results})
    print(f"{'category':22} {'n':>3}  {'retrieval':>9}  {'answer':>7}")
    for category in categories:
        rows = [r for r in results if r["category"] == category]
        print(f"{category:22} {len(rows):>3}  {_rate([r['retrieval_ok'] for r in rows]):>9}  "
              f"{_rate([r['answer_ok'] for r in rows]):>7}")
    print(f"{'TOTAL':22} {len(results):>3}  {_rate([r['retrieval_ok'] for r in results]):>9}  "
          f"{_rate([r['answer_ok'] for r in results]):>7}")


def compare(before: list[dict], after: list[dict]) -> None:
    by_id = {r["id"]: r for r in before}
    regressions, fixes = [], []
    for row in after:
        old = by_id.get(row["id"])
        if not old:
            continue
        if old["answer_ok"] is False and row["answer_ok"] is True:
            fixes.append(row["id"])
        elif old["answer_ok"] is True and row["answer_ok"] is False:
            regressions.append(row["id"])
    print(f"\nfixed by the new pipeline ({len(fixes)}): {', '.join(fixes) or '-'}")
    print(f"regressions ({len(regressions)}): {', '.join(regressions) or '-'}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--compare", action="store_true", help="also run the frozen baseline")
    parser.add_argument("--retrieval-only", action="store_true", help="skip LLM generation")
    parser.add_argument("--category", type=str, default=None)
    parser.add_argument("--out", type=str, default=None, help="write per-item JSON results")
    parser.add_argument("--server-url", type=str, default=LLM_SERVER_URL,
                        help="LLM server to evaluate against (rag.sweep uses this)")
    parser.add_argument("--label", type=str, default=None,
                        help="name for this run, stored in the provenance block")
    args = parser.parse_args()

    items = load_golden()
    if args.category:
        items = [i for i in items if i["category"] == args.category]

    from rag.pipeline import RAGPipeline

    # Collected before the run so a server that dies midway is not silently
    # recorded as the one that produced the numbers.
    record = provenance.collect(llm_server_url=args.server_url, label=args.label)
    print("=== 실행 환경 ===")
    print(provenance.format_block(record))
    if record["llm_server"].get("cmdline") is None:
        print("  경고: llama-server 명령줄을 읽지 못했습니다. -b/-ub 가 기록되지 "
              "않아 이 결과는 기록만으로 재현할 수 없습니다.")

    current = RAGPipeline(llm_server_url=args.server_url)
    after = run(current, items, args.retrieval_only)
    current.close()

    before = None
    if args.compare:
        from rag.baseline import BaselinePipeline

        baseline = BaselinePipeline()
        before = run(baseline, items, args.retrieval_only)
        baseline.close()
        summarize(before, "BASELINE (500자 고정 청킹, top-2, porter unicode61)")

    summarize(after, "CURRENT (구조 인식 청킹, top-4, Kiwi 형태소 BM25)")
    if before and not args.retrieval_only:
        compare(before, after)

    if args.out:
        payload = {"provenance": record, "current": after, "baseline": before}
        with open(args.out, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2)
        print(f"\nper-item results written to {args.out}")


if __name__ == "__main__":
    main()
