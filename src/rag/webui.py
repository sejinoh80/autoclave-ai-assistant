"""Minimal chat webui with a manual.db retrieval on/off toggle.

Own lightweight page (stdlib http.server only, no new dependencies) rather
than llama.cpp's built-in webui, so the RAG on/off comparison can be a real
button without touching llama.cpp's vendored frontend. It calls RAGPipeline
directly, which in turn talks to the two llama-server instances
(run_llama_server.sh, run_embedding_server.sh) over HTTP — start both first.

Usage:
    uv run python -m rag.webui
    ./run_webui.sh
"""

import json
import os
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from rag.pipeline import RAGPipeline

STATIC_DIR = Path(__file__).resolve().parent / "static"
# Loopback by default: this page has no authentication and it serves
# medical-device instructions, so it is not reachable from the network unless
# someone deliberately asks for it (RAG_WEBUI_HOST=0.0.0.0).
HOST = os.environ.get("RAG_WEBUI_HOST", "127.0.0.1")
PORT = int(os.environ.get("RAG_WEBUI_PORT", "8090"))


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

        pipeline = RAGPipeline()
        try:
            if use_rag:
                chunks, stream = pipeline.stream_answer_with_sources(query)
            else:
                chunks, stream = [], pipeline.stream_answer_without_context(query)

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
            })
        except Exception as e:  # LLM/embedding server unreachable, etc.
            self._write_event({
                "type": "error",
                "error": str(e),
                "elapsed": round(time.perf_counter() - started, 3),
            })
        finally:
            pipeline.close()

    def log_message(self, format: str, *args) -> None:
        pass


def main() -> None:
    server = ThreadingHTTPServer((HOST, PORT), Handler)
    print(f"RAG webui: http://{HOST}:{PORT}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
