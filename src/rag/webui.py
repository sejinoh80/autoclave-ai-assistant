"""Minimal chat webui with a manual.db retrieval on/off toggle.

Own lightweight page (stdlib http.server only, no new dependencies) rather
than llama.cpp's built-in webui, so the RAG on/off comparison can be a real
button without touching llama.cpp's vendored frontend. It calls RAGPipeline
directly, which in turn talks to the two llama-server instances
(run_llama_server.sh, run_embedding_server.sh) over HTTP — start both first.

Startup builds one pipeline and warms it (Kiwi, the embedding server, the
system-prompt KV cache) before binding the port, so the first question is not
slower than the rest. Warming is best-effort and bounded; if the model servers
are not up yet it prints and carries on.

Usage:
    uv run python -m rag.webui
    ./run_webui.sh
"""

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from rag.pipeline import RAGPipeline
from rag.timing import Timeline

STATIC_DIR = Path(__file__).resolve().parent / "static"
HOST = "127.0.0.1"
PORT = 8090

# One pipeline for the process, built and warmed before the port opens.
# Per-request construction made the first question pay for Kiwi's analyzer
# build and for llama-server processing the system prompt with an empty KV
# cache, and re-opened manual.db (and re-loaded sqlite-vec) on every question
# after that. The connection is shared across handler threads, so retrieval is
# serialized by _retrieval_lock; generation is not, because it streams and
# llama-server serializes it anyway on its single slot.
_pipeline: RAGPipeline | None = None
_retrieval_lock = threading.Lock()


class Handler(BaseHTTPRequestHandler):
    def _send_json(self, status: int, payload: dict) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_file(self, path: Path, content_type: str) -> None:
        body = path.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        if self.path == "/":
            self._send_file(STATIC_DIR / "index.html", "text/html; charset=utf-8")
        else:
            self.send_error(404)

    def _write_event(self, event: dict) -> None:
        self.wfile.write((json.dumps(event, ensure_ascii=False) + "\n").encode("utf-8"))
        self.wfile.flush()

    def do_POST(self) -> None:
        if self.path != "/api/chat":
            self.send_error(404)
            return

        # Wall-clock from the moment the request lands here until the last
        # token is streamed out; the browser shows it under the answer.
        started = time.perf_counter()

        length = int(self.headers.get("Content-Length", 0))
        try:
            body = json.loads(self.rfile.read(length) or b"{}")
        except json.JSONDecodeError:
            self._send_json(400, {"error": "invalid JSON body"})
            return

        query = str(body.get("query", "")).strip()
        use_rag = bool(body.get("rag", True))
        if not query:
            self._send_json(400, {"error": "query is required"})
            return

        # Streamed as newline-delimited JSON events (sources, then deltas,
        # then done/error) so the browser can render tokens as they arrive.
        self.send_response(200)
        self.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()

        timeline = Timeline()
        try:
            if use_rag:
                with _retrieval_lock:
                    chunks, stream = _pipeline.stream_answer_with_sources(
                        query, timeline=timeline
                    )
            else:
                chunks, stream = [], _pipeline.stream_answer_without_context(
                    query, timeline=timeline
                )

            self._write_event({"type": "sources", "chunks": [
                {
                    "id": c["id"],
                    "page": c["page"],
                    "section": (
                        f"{c['section_no']}. {c['section_title']}"
                        if c.get("section_no") and c.get("section_title") else ""
                    ),
                    "subsection": c.get("subsection") or "",
                    "content_type": c.get("content_type", ""),
                    "safety_critical": c.get("safety_critical", False),
                    "text": c["text"],
                }
                for c in chunks
            ]})
            for piece in stream:
                self._write_event({"type": "delta", "text": piece})
            self._write_event({
                "type": "done",
                "elapsed": round(time.perf_counter() - started, 3),
                # Stage breakdown, so a slow answer says *which* stage was slow.
                # See rag.timing; rag.bench aggregates the same numbers over the
                # golden set.
                "timings": timeline.as_dict(),
            })
        except Exception as e:  # LLM/embedding server unreachable, etc.
            self._write_event({
                "type": "error",
                "error": str(e),
                "elapsed": round(time.perf_counter() - started, 3),
                "timings": timeline.as_dict(),
            })

    def log_message(self, format: str, *args) -> None:
        pass


def main() -> None:
    global _pipeline
    _pipeline = RAGPipeline(check_same_thread=False)
    print("warming up (Kiwi, embedding server, system-prompt KV) ...", flush=True)
    warm_started = time.perf_counter()
    _pipeline.warmup()
    print(f"warmup done in {time.perf_counter() - warm_started:.1f}s")

    server = ThreadingHTTPServer((HOST, PORT), Handler)
    print(f"RAG webui: http://{HOST}:{PORT}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        _pipeline.close()


if __name__ == "__main__":
    main()
