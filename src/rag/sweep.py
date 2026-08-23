"""Runs the golden set under several llama-server configurations.

A single evaluation run cannot support a claim about answer accuracy on this
pipeline. Changing only -ub -- the physical batch size, which alters how a
prompt is split for the compute graph and nothing else -- moves the score by
5.4 points (4 of 74 items): 98.6% at the default 512, 93.2% at 256 and at 128.
Across -ub values only 23-24 of 74 answers match textually at all. So an A/B
where the two arms differ by less than that is unresolved, and reporting it as
an improvement is how a regression gets shipped as a fix.

This module samples that band deliberately: it evaluates the same pipeline
against several server configurations that differ only in numerically
irrelevant ways, and reports the spread alongside the mean. A change is only
credible when it moves the whole distribution.

Usage:
    uv run python -m rag.sweep                       # 4 configs, full golden set
    uv run python -m rag.sweep --category spec       # quick smoke run
    uv run python -m rag.sweep --out data/sweep.json

The embedding server is NOT restarted per configuration: query embeddings feed
retrieval, which is deterministic and already verified identical across these
settings. Start it as usual (./run_embedding_server.sh) before running this.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import statistics
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path

from rag import provenance
from rag.config import BASE_DIR, LLM_MODEL_PATH
from rag.evaluate import load_golden, run, summarize

SERVER_SCRIPT = BASE_DIR / "run_llama_server.sh"
BINARY = BASE_DIR / "llama.cpp" / "build" / "bin" / "llama-server"

# Perturbations that must not change what a correct answer is. Batch sizes only
# decide how many tokens go through the compute graph at once; any difference
# they produce is floating-point accumulation order. That is exactly the
# property we want to sample.
# Only -ub is swept. -b was measured inert: -b 2048 and -b 1024 at the same
# -ub produced byte-identical answers on all 74 items, so varying it only costs
# 15 minutes per run.
CONFIGS: list[tuple[str, list[str]]] = [
    ("ub512", ["-ub", "512"]),     # llama.cpp default; run_llama_server.sh
    ("ub256", ["-ub", "256"]),
    ("ub128", ["-ub", "128"]),
]

# Flags this module supplies itself; anything matching is stripped from the
# deployment script's argument list before the perturbation is appended.
_OVERRIDDEN = {"-b", "--batch-size", "-ub", "--ubatch-size", "--port"}


def base_flags() -> list[str]:
    """The deployment flags, read from run_llama_server.sh.

    Read rather than duplicated on purpose. A sweep that silently drifts from
    the flags the device actually runs measures nothing, and a copy in this
    file would drift the first time run_llama_server.sh is tuned.
    """
    text = SERVER_SCRIPT.read_text(encoding="utf-8")
    match = re.search(r'^exec\s+"\$BINARY"\s*\\\n(.*?)(?=\n\s*\n|\n[^\s\\])',
                      text, re.M | re.S)
    if not match:
        raise SystemExit(
            f"could not find the exec line in {SERVER_SCRIPT}; rag.sweep reads "
            "the deployment flags from there and refuses to guess them"
        )
    tokens = shlex.split(match.group(1).replace("\\\n", " "))
    tokens = [t.replace("$MODEL", str(LLM_MODEL_PATH)) for t in tokens]

    flags: list[str] = []
    skip = 0
    for i, token in enumerate(tokens):
        if skip:
            skip -= 1
            continue
        if token in _OVERRIDDEN:
            skip = 1                       # also drop the flag's value
            continue
        flags.append(token)
    return flags


def _wait_healthy(port: int, timeout_s: float) -> bool:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5) as r:
                if json.loads(r.read().decode()).get("status") == "ok":
                    return True
        except (urllib.error.URLError, OSError, ValueError):
            pass
        time.sleep(1)
    return False


def _launch(flags: list[str], port: int, log_path: Path):
    env = dict(os.environ)
    # The bundled binary's RUNPATH points at the build machine; the same
    # override run_llama_server.sh applies.
    env["LD_LIBRARY_PATH"] = os.pathsep.join(
        filter(None, [str(BINARY.parent), env.get("LD_LIBRARY_PATH", "")])
    )
    argv = [str(BINARY), *flags, "--port", str(port)]
    with log_path.open("wb") as log:
        return subprocess.Popen(argv, stdout=log, stderr=subprocess.STDOUT, env=env)


def evaluate_under(flags: list[str], port: int, items: list[dict],
                   label: str, log_path: Path) -> tuple[list[dict], dict]:
    from rag.pipeline import RAGPipeline

    process = _launch(flags, port, log_path)
    try:
        if not _wait_healthy(port, timeout_s=300):
            raise SystemExit(f"[{label}] llama-server did not become healthy; see {log_path}")
        url = f"http://127.0.0.1:{port}/v1"
        record = provenance.collect(llm_server_url=url, label=label)
        # Templates off: they answer 12 of the golden-set items without the
        # model at all, identically under every configuration here, which would
        # damp exactly the flag sensitivity this sweep measures.
        pipeline = RAGPipeline(llm_server_url=url, use_templates=False)
        try:
            return run(pipeline, items), record
        finally:
            pipeline.close()
    finally:
        process.terminate()
        try:
            process.wait(timeout=30)
        except subprocess.TimeoutExpired:
            process.kill()


def _accuracy(results: list[dict]) -> float:
    graded = [r["answer_ok"] for r in results if r["answer_ok"] is not None]
    return 100 * sum(graded) / len(graded)


def report(runs: list[tuple[str, list[dict]]]) -> dict:
    scores = {label: _accuracy(rows) for label, rows in runs}
    values = list(scores.values())
    spread = max(values) - min(values)

    print("\n=== 설정별 정답 정확도 ===")
    for label, score in scores.items():
        print(f"  {label:16s} {score:5.1f}%")
    mean = statistics.mean(values)
    stdev = statistics.stdev(values) if len(values) > 1 else 0.0
    print(f"  {'평균':16s} {mean:5.1f}%   (표준편차 {stdev:.1f}, 최대-최소 {spread:.1f})")

    # Which items are actually stable? An item that flips between configurations
    # tells you nothing about a change you are evaluating.
    per_item: dict[str, set] = {}
    for _, rows in runs:
        for row in rows:
            per_item.setdefault(row["id"], set()).add(row["answer_ok"])
    unstable = sorted(i for i, v in per_item.items() if len(v) > 1)
    always_wrong = sorted(i for i, v in per_item.items() if v == {False})
    print(f"\n  설정에 따라 뒤집히는 문항 ({len(unstable)}): {', '.join(unstable) or '-'}")
    print(f"  모든 설정에서 오답 ({len(always_wrong)}): {', '.join(always_wrong) or '-'}")
    if spread == 0:
        print(f"\n  → 이 {len(per_item)}문항에서는 설정 간 차이가 없었다. 전체 골든셋을 "
              "돌리기 전에는 판별 한계를 0으로 간주하지 말 것.")
    else:
        print(f"\n  → 이 골든셋에서 {spread:.1f} 포인트({round(spread * len(per_item) / 100)}문항) "
              "미만의 차이는 판별 불가로 취급할 것.")
    return {"scores": scores, "mean": mean, "stdev": stdev, "spread": spread,
            "unstable_items": unstable, "always_wrong_items": always_wrong}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--category", type=str, default=None)
    parser.add_argument("--port", type=int, default=8099,
                        help="port for the servers this module starts (not 8080)")
    parser.add_argument("--out", type=str, default=None)
    parser.add_argument("--configs", type=str, default=None,
                        help="comma-separated subset of config names")
    parser.add_argument("--model", type=str, default=None,
                        help="GGUF to evaluate instead of the deployed one; the "
                             "provenance block records its SHA-256")
    args = parser.parse_args()

    items = load_golden()
    if args.category:
        items = [i for i in items if i["category"] == args.category]

    configs = CONFIGS
    if args.configs:
        wanted = {c.strip() for c in args.configs.split(",")}
        configs = [c for c in CONFIGS if c[0] in wanted]
        unknown = wanted - {c[0] for c in CONFIGS}
        if unknown:
            raise SystemExit(f"unknown config names: {', '.join(sorted(unknown))}")

    base = base_flags()
    if args.model:
        # Swap the -m value rather than appending: llama-server would take the
        # first one and the record would name a file that was never loaded.
        model_path = Path(args.model).resolve()
        if not model_path.is_file():
            raise SystemExit(f"no such model file: {model_path}")
        base[base.index("-m") + 1] = str(model_path)
    print(f"기준 플래그 ({SERVER_SCRIPT.name}): {' '.join(base)}")
    print(f"문항 {len(items)}개 × 설정 {len(configs)}개\n")

    log_dir = Path(args.out).parent if args.out else BASE_DIR / "data"
    runs, records = [], {}
    for label, perturbation in configs:
        print(f"--- {label}: {' '.join(perturbation)} ---", flush=True)
        started = time.time()
        rows, record = evaluate_under(base + perturbation, args.port, items,
                                      label, log_dir / f"sweep-{label}.log")
        runs.append((label, rows))
        records[label] = record
        summarize(rows, f"{label} ({time.time() - started:.0f}s)")

    summary = report(runs)

    if args.out:
        payload = {"summary": summary,
                   "runs": {label: rows for label, rows in runs},
                   "provenance": records}
        Path(args.out).write_text(json.dumps(payload, ensure_ascii=False, indent=2),
                                  encoding="utf-8")
        print(f"\n결과 저장: {args.out}")


if __name__ == "__main__":
    main()
