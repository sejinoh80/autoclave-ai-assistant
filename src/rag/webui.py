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

from rag.config import EMBED_SERVER_URL, LLM_SERVER_URL
from rag.pipeline import RAGPipeline
from rag.warmup import warm_in_background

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

    @staticmethod
    def _timing(stats: dict, llm_started: float | None,
                first_token_at: float | None, ended: float) -> dict:
        """Assemble the phase breakdown sent alongside the total.

        Every phase is optional on purpose. A no-retrieval question has no
        embed or search, a cross-device refusal never calls the LLM at all,
        and `server` is missing whenever the backend is not llama.cpp or the
        request died before its final chunk -- so the page has to render
        whatever subset actually happened rather than assume all of them.
        """
        timing: dict = {}
        # Which path produced the answer, when it was not the model: a template
        # rendered straight from a table row, or a cross-device refusal. Both
        # are legitimately missing every model timing, and a breakdown that
        # only omits them looks like a measurement that failed.
        if stats.get("path"):
            timing["path"] = stats["path"]
        for phase in ("setup", "embed", "search"):
            if phase in stats:
                timing[phase] = round(stats[phase], 3)

        if llm_started is not None and not stats.get("llm_skipped"):
            if first_token_at is None:
                # No token ever arrived, so the whole wait was prefill (or a
                # failure during it); calling any of it decode would be wrong.
                timing["prefill"] = round(ended - llm_started, 3)
                timing["decode"] = 0.0
            else:
                # Client-side prefill: this is time-to-first-token, so it also
                # contains connect, queue and transport. `server.prompt_ms`
                # below is the model's share of it, and the gap between them
                # is what the network and the queue cost.
                timing["prefill"] = round(first_token_at - llm_started, 3)
                timing["decode"] = round(ended - first_token_at, 3)

        if "server" in stats:
            timing["server"] = stats["server"]
        return timing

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

        # Phase timings behind the total. On the Pi a query is dominated by the
        # model, but "dominated" was all a single elapsed number could say: a
        # slow retrieval, a cold prompt cache and a slow decode all look
        # identical in it, and they call for three different fixes.
        stats: dict = {}
        llm_started: float | None = None
        first_token_at: float | None = None

        pipeline = RAGPipeline()
        # Counted separately because it is not free: it opens manual.db and
        # loads the sqlite-vec extension, once per request.
        stats["setup"] = time.perf_counter() - started
        try:
            if use_rag:
                chunks, stream = pipeline.stream_answer_with_sources(query, stats=stats)
            else:
                chunks, stream = [], pipeline.stream_answer_without_context(query, stats=stats)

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
            # The generator issues no HTTP request until it is first advanced,
            # so the generation clock starts here and not where it was built.
            llm_started = time.perf_counter()
            for piece in stream:
                if first_token_at is None:
                    first_token_at = time.perf_counter()
                self._write_event({"type": "delta", "text": piece})
            ended = time.perf_counter()
            self._write_event({
                "type": "done",
                "elapsed": round(ended - started, 3),
                "timing": self._timing(stats, llm_started, first_token_at, ended),
            })
        except Exception as e:  # LLM/embedding server unreachable, etc.
            ended = time.perf_counter()
            self._write_event({
                "type": "error",
                "error": str(e),
                "elapsed": round(ended - started, 3),
                # Partial timings still say which phase it died in, which is
                # most of the diagnosis when a server is unreachable.
                "timing": self._timing(stats, llm_started, first_token_at, ended),
            })
        finally:
            pipeline.close()

    def log_message(self, format: str, *args) -> None:
        pass


def main() -> None:
    server = ThreadingHTTPServer((HOST, PORT), Handler)
    print(f"RAG webui: http://{HOST}:{PORT}")
    # Both servers, at startup rather than at the first query. A half-pointed
    # setup (one remote, one still on loopback) is otherwise invisible until a
    # question fails, and the failure names only whichever server is called
    # first -- which is the embedding one, not the one usually being changed.
    # flush: stdout is block-buffered when this is redirected to a log, and a
    # banner that only appears once the server is killed is no help at all.
    print(f"  llm:   {LLM_SERVER_URL}", flush=True)
    print(f"  embed: {EMBED_SERVER_URL}", flush=True)
    # Prefill the fixed head of every prompt now rather than inside the first
    # question. On a daemon thread: it takes ~12 s on the Pi and the page must
    # be serving before then, if only to say the servers are still coming up.
    # RAG_WARMUP=0 skips it; see rag.warmup for what it does and does not buy.
    warm_in_background()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
