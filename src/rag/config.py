"""Central configuration for the RAG pipeline."""

import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent.parent

DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"

PDF_PATH = DATA_DIR / "500V-manual.pdf"

# Single-file deliverable: sqlite-vec vectors + FTS5 index + source chunks
# all live in this one database file.
DB_PATH = DATA_DIR / "manual.db"

# Snapshot of the first-iteration index, used only by rag.evaluate to measure
# the before/after difference on the golden set.
BASELINE_DB_PATH = DATA_DIR / "manual_baseline.db"

GOLDEN_SET_PATH = DATA_DIR / "golden_set.json"

# Transcriptions of image-only content (wiring diagram, panel layout, button
# icons) that text extraction cannot reach. See rag.chunking._figure_chunks.
FIGURES_PATH = DATA_DIR / "figures.json"

# Where the two model servers live. A query needs both of them, and naming
# them one at a time half-worked in a way that pointed at the wrong culprit:
# retrieval calls the embedding server first, so setting only
# RAG_LLM_SERVER_URL failed with a connection error against loopback:8081
# before the correctly-pointed LLM was ever reached. RAG_REMOTE_HOST moves
# both together, which is the thing that is actually true of a remote setup:
#   RAG_REMOTE_HOST=192.168.0.53 ./run_webui.sh
# A per-server variable still wins over it, for the rarer split where the two
# servers really are on different machines. Loopback otherwise, which is what
# the device itself runs.
_REMOTE_HOST = os.environ.get("RAG_REMOTE_HOST", "").strip()


def _server_url(env_var: str, port: int) -> str:
    explicit = os.environ.get(env_var, "").strip()
    if explicit:
        return explicit
    if not _REMOTE_HOST:
        return f"http://127.0.0.1:{port}/v1"
    # Accept "192.168.0.53", "http://192.168.0.53" and a trailing slash alike.
    # This is a host, not a URL, but typing it as one is the obvious slip and
    # silently building "http://http://..." would be a worse error message
    # than any this is meant to prevent.
    host = _REMOTE_HOST.split("://", 1)[-1].strip("/")
    return f"http://{host}:{port}/v1"


# Qwen3.5-0.8B is NOT loaded in-process. It runs behind a separate
# OpenAI-compatible HTTP server (llama-server) that this app calls as a
# client. Start it before running rag.cli / rag.pipeline, e.g.:
#   llama-server -m models/Qwen3.5-0.8B-Q4_K_M.gguf \
#     --port 8080 -t 4 -c 4096 -np 1 \
#     --cache-type-k q8_0 --cache-type-v q8_0 --cache-reuse 256
LLM_MODEL_PATH = MODELS_DIR / "Qwen3.5-0.8B-Q4_K_M.gguf"
LLM_SERVER_URL = _server_url("RAG_LLM_SERVER_URL", 8080)
# 600s, not 120s: on the Raspberry Pi 4 target a single query is estimated at
# 3.5-6 minutes (a ~1400-token prompt at an estimated 12-18 tok/s, then
# generation at 3-4 tok/s), so 120s would fail every request. Re-measure on the
# device and tighten this once real numbers exist.
LLM_REQUEST_TIMEOUT = 600.0  # seconds

# EmbeddingGemma also runs behind its own llama-server instance (kept
# separate from the LLM server so both can stay warm independently, e.g.
# on resource-constrained targets like a Raspberry Pi). Start it with:
#   ./run_embedding_server.sh
EMBED_MODEL_PATH = MODELS_DIR / "embeddinggemma-300m-Q4_K_M.gguf"
EMBED_SERVER_URL = _server_url("RAG_EMBED_SERVER_URL", 8081)
EMBED_REQUEST_TIMEOUT = 60.0  # seconds

# EmbeddingGemma-300m default output dimension (supports Matryoshka
# truncation to 512/256/128 if you need a smaller vector table).
EMBED_DIM = 768

# Chunking
# Chunks are packed from whole instructions and whole table rows, so these are
# budgets rather than hard cut points: an atom is never split to satisfy them.
TARGET_CHUNK_CHARS = 800
MAX_CHUNK_CHARS = 1400

# Retrieval
VECTOR_TOP_K = 12
BM25_TOP_K = 12
RRF_K = 60             # RRF smoothing constant
# The baseline passed only 2 chunks (~1000 chars) into a 4096-token context,
# which could not fit even one of the manual's tables. Error-code and
# sterilization-time answers need several sibling rows in view at once.
#
# 4, not 8, on two grounds that hold independently of the model:
#   * Retrieval recall is 100% on the golden set at 4, 6 and 8, and drops to
#     98.5% only at 3. Retrieval is deterministic (SQL + RRF), so this is a
#     hard measurement.
#   * Prompt size falls from a median of 2550 tokens to 1428 (max 3595 -> 2137).
#     On the Raspberry Pi 4 target, prompt processing dominates latency, so this
#     is roughly a minute per query.
#
# Answer accuracy points the same way at the deployment configuration -- 98.6%
# at 4 versus 93.2% at 8 -- but is weak evidence on its own, because the score
# also moves 5.4 points with llama-server's physical batch size alone
# (rag.sweep, full golden set, temperature 0, FINAL_TOP_K=4):
#
#                          -ub 512   -ub 256   -ub 128     mean
#     distributed model       98.6%     93.2%     93.2%    95.0%
#     embd-q4K candidate      91.9%     97.3%     98.6%    95.9%
#
# The ranking inverts between two models that average the same, so no -ub value
# is "better" -- the spread is measurement noise an A/B has to average over,
# not a property to tune. -b is inert: -b 2048 and -b 1024 at the same -ub gave
# byte-identical answers on all 74 items. Across different -ub values only
# 23-24 of 74 answers match textually, so this is not a marginal perturbation.
#
# Answers are exactly reproducible for fixed flags (independent runs matched
# character for character), so this is configuration sensitivity, not sampling
# noise. Treat any golden-set difference below ~5 points (4 items) as
# unresolved unless rag.sweep reproduces it across configurations, and keep the
# provenance block (rag.provenance) with every archived result.
FINAL_TOP_K = 4

# Answer the queries that resolve to exactly one table row -- a fault code, a
# sterilization course -- by rendering that row, without calling the LLM at
# all (rag.templates). Retrieval already identifies those rows deterministically
# (see error_code_search / cycle_course_search), and the model's only remaining
# job is to restate cells it must copy verbatim anyway. On the Raspberry Pi 4
# that restatement is the whole answer time: ~48 s of decode that the server's
# prompt cache cannot remove, because it caches prefill and not generation.
#
# Measured on the golden set: fires on 12 of 74 questions, 12 of 12 graded
# correct, in place of a 96 s (cold) / 48 s (prompt-cache hit) round trip.
#
# RAG_TEMPLATE_ANSWERS=0 disables it. Turn it off to measure the model on those
# same questions -- the template path is model- and flag-independent, so leaving
# it on would hide any movement in exactly the 12 items it covers.
TEMPLATE_ANSWERS = os.environ.get("RAG_TEMPLATE_ANSWERS", "1").strip() != "0"

# llama.cpp runtime
N_CTX = 4096
N_THREADS = 4
N_GPU_LAYERS = 0        # set > 0 to offload to GPU if available
