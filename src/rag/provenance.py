"""Records exactly what produced an evaluation result.

Why this module exists: golden-set answer accuracy on this pipeline moves by
about 5 points (4 of 74 items) in response to llama-server's -b/-ub flags,
which only change how a prompt is split into physical batches and are supposed
to be numerically irrelevant. Measured at temperature 0:

                       -ub 512   -ub 256   -ub 128     mean
    distributed model    98.6%     93.2%     93.2%    95.0%
    embd-q4K candidate   91.9%     97.3%     98.6%    95.9%

The ranking inverts between two models that average the same, so which -ub wins
is not a property of the flag. -b is inert (two values produced byte-identical
answers on all 74 items); only the physical batch matters, and across -ub values
only 23-24 of 74 answers even match textually. Answers are exactly reproducible for a fixed set of flags --
independent runs matched character for character -- so this is configuration
sensitivity, not sampling noise. That makes a bare accuracy number useless as
verification evidence: it is only meaningful together with the configuration
that produced it. README keeps eval results as medical-device software
verification records, so every archived result carries this block.

The server's own /props endpoint is not sufficient. It reports the model, the
context size, the sampling parameters and the build, but NOT n_batch or
n_ubatch -- the very flags responsible for the swing above. So the actual
command line is read from /proc instead, matched by listening port.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import urllib.error
import urllib.request
from pathlib import Path

from rag import config

# Sampling fields worth pinning down. The rest of /props is chat-template and
# UI noise that would bury the parts a reviewer actually needs to compare.
_SAMPLING_KEYS = (
    "temperature", "top_k", "top_p", "min_p", "typical_p", "repeat_penalty",
    "repeat_last_n", "presence_penalty", "frequency_penalty", "dry_multiplier",
    "dry_base", "dry_allowed_length", "dry_penalty_last_n", "mirostat",
    "samplers", "reasoning_format",
)


def _get_json(url: str, timeout: float = 10.0):
    with urllib.request.urlopen(url, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def _server_cmdline(port: int) -> list[str] | None:
    """The llama-server command line for `port`, read from /proc.

    Matched by port rather than by pid so the caller does not have to track
    processes it did not start. Returns None when no match is found, which is
    the normal case for a server on another host -- callers should record that
    absence rather than silently reporting a run as fully described.
    """
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        try:
            raw = (entry / "cmdline").read_bytes()
        except OSError:      # process exited between iterdir and read
            continue
        argv = [part for part in raw.split(b"\0") if part]
        if not argv or b"llama-server" not in argv[0]:
            continue
        decoded = [part.decode("utf-8", "replace") for part in argv]
        if "--port" in decoded and decoded[decoded.index("--port") + 1] == str(port):
            return decoded
    return None


def _file_identity(path) -> dict:
    """Size and SHA-256 of a file. Model files are named in the eval record by
    content, not by path: `models/model.gguf` says nothing about which
    quantization was actually loaded."""
    path = Path(path)
    if not path.is_file():
        return {"path": str(path), "present": False}
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return {
        "path": str(path),
        "present": True,
        "bytes": path.stat().st_size,
        "sha256": digest.hexdigest(),
    }


def _git_revision() -> dict:
    def run(*args):
        try:
            return subprocess.run(
                ["git", *args], cwd=config.BASE_DIR, capture_output=True,
                text=True, timeout=10,
            ).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            return ""

    head = run("rev-parse", "HEAD")
    dirty = run("status", "--porcelain")
    return {
        "head": head or None,
        # A result produced from an uncommitted tree cannot be reproduced from
        # the revision alone, so the record says so instead of implying it can.
        "dirty": bool(dirty),
        "dirty_paths": sorted(line[3:] for line in dirty.splitlines()) if dirty else [],
    }


def _server_block(url: str, port: int) -> dict:
    block: dict = {"url": url, "cmdline": _server_cmdline(port)}
    if block["cmdline"] is None:
        block["cmdline_note"] = (
            "no local llama-server found listening on this port; batch sizes "
            "(-b/-ub) are therefore unrecorded and this run is not fully "
            "reproducible from the record"
        )
    try:
        props = _get_json(f"{url.rstrip('/').removesuffix('/v1')}/props")
    except (urllib.error.URLError, OSError, ValueError) as exc:
        block["props_error"] = f"{type(exc).__name__}: {exc}"
        return block
    generation = props.get("default_generation_settings", {})
    params = generation.get("params", {})
    block.update({
        "build_info": props.get("build_info"),
        "model_path": props.get("model_path"),
        "model_ftype": props.get("model_ftype"),
        "n_ctx": generation.get("n_ctx"),
        "total_slots": props.get("total_slots"),
        "sampling": {k: params[k] for k in _SAMPLING_KEYS if k in params},
    })
    return block


def collect(llm_server_url: str = config.LLM_SERVER_URL,
            embed_server_url: str = config.EMBED_SERVER_URL,
            db_path=config.DB_PATH,
            label: str | None = None) -> dict:
    """Everything needed to reproduce, or to refuse to compare against, a run."""
    llm = _server_block(llm_server_url, 8080 if "8080" in llm_server_url
                        else int(llm_server_url.rsplit(":", 1)[1].split("/")[0]))
    embed = _server_block(embed_server_url,
                          int(embed_server_url.rsplit(":", 1)[1].split("/")[0]))

    # Hash the model the server actually loaded, not the one config.py names:
    # a sweep may point the client at a server running a different file.
    llm_model = llm.get("model_path") or config.LLM_MODEL_PATH
    embed_model = embed.get("model_path") or config.EMBED_MODEL_PATH

    with open(config.GOLDEN_SET_PATH, encoding="utf-8") as handle:
        golden = json.load(handle)

    return {
        "label": label,
        "git": _git_revision(),
        "retrieval": {
            "VECTOR_TOP_K": config.VECTOR_TOP_K,
            "BM25_TOP_K": config.BM25_TOP_K,
            "RRF_K": config.RRF_K,
            "FINAL_TOP_K": config.FINAL_TOP_K,
            "EMBED_DIM": config.EMBED_DIM,
        },
        # Both are environment-variable switches that change the token stream
        # the model reads, so git revision alone does not identify the run.
        # An archived result without these cannot be compared against one with
        # them (see README, "지연시간").
        "prompt": {
            "MERGE_SIBLING_TABLE_ROWS": config.MERGE_SIBLING_TABLE_ROWS,
            "CONCISE_ANSWER": config.CONCISE_ANSWER,
        },
        "golden_set": {
            "version": golden.get("version"),
            "device": golden.get("device"),
            "items": len(golden.get("items", [])),
        },
        "index": _file_identity(db_path),
        "llm_server": llm,
        "llm_model": _file_identity(llm_model),
        "embedding_server": embed,
        "embedding_model": _file_identity(embed_model),
    }


def format_block(record: dict) -> str:
    """One-screen summary for the terminal; the JSON keeps the full detail."""
    llm, embed = record["llm_server"], record["embedding_server"]
    git = record["git"]
    lines = [
        f"label        : {record.get('label') or '-'}",
        f"git          : {(git['head'] or '?')[:12]}"
        f"{' (uncommitted changes present)' if git['dirty'] else ''}",
        f"retrieval    : " + ", ".join(f"{k}={v}" for k, v in record["retrieval"].items()),
        f"prompt       : " + ", ".join(f"{k}={v}" for k, v in record.get("prompt", {}).items()),
        f"golden set   : v{record['golden_set']['version']}, "
        f"{record['golden_set']['items']} items",
        f"index        : {Path(record['index']['path']).name} "
        f"sha256={record['index'].get('sha256', '?')[:12]}",
        f"llm model    : {Path(record['llm_model']['path']).name} "
        f"sha256={record['llm_model'].get('sha256', '?')[:12]} ({llm.get('model_ftype')})",
        f"llm server   : build {llm.get('build_info')}, n_ctx={llm.get('n_ctx')}",
        f"llm flags    : {' '.join(llm['cmdline'][1:]) if llm.get('cmdline') else 'UNRECORDED'}",
        f"embed model  : {Path(record['embedding_model']['path']).name} "
        f"sha256={record['embedding_model'].get('sha256', '?')[:12]}",
        f"embed flags  : {' '.join(embed['cmdline'][1:]) if embed.get('cmdline') else 'UNRECORDED'}",
    ]
    return "\n".join("  " + line for line in lines)
