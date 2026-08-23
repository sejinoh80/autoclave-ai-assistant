"""Prefill the fixed head of every prompt once, at startup.

On the Raspberry Pi 4 the first question of a session pays for prompt
processing that every later question gets for free. llama-server keeps the
previous prompt's KV in the slot and reuses the longest common prefix, so from
the second query onwards the system message is already there -- measured on the
Pi, consecutive queries report 319 tokens cached without anything asking for
it. The first query has nothing to share a prefix with, so it prefills those
tokens itself.

That head is not small. Of a ~1,400-token retrieval prompt, roughly 370 tokens
are fixed text: the 314-token system message plus the context intro and the
opening tag. At the ~29 tok/s the Pi measured for prompt processing that is
about 12 seconds of the first query's 48.6 s -- spent re-deriving KV for text
that never changes.

So derive it before anyone is waiting. One request carrying exactly the fixed
head, sent at webui startup, leaves that KV in the slot; the first real
question then reports it as cached and prefills only its retrieved chunks.

What this does not do, and it is the larger half: the retrieved chunks differ
per question, so they are prefilled every time regardless, and generation is
untouched -- a prompt cache removes prefill, never decode. This shortens one
query per server start. It is not a fix for the 96 s round trip; see the
Raspberry Pi section of the README for what actually moves that number.

Correctness is not at stake either way. The warm-up sends the same static text
the real prompt begins with and throws the answer away; a failed or skipped
warm-up costs latency on one query and nothing else. It is therefore
best-effort by construction: never raises, never blocks startup.

Two costs worth knowing before leaving it on:

  * It holds the single slot (-np 1) for those ~12 s. A question asked inside
    that window queues behind it.
  * With -cram set, llama-server saves the idle slot to the prompt cache, so
    the warm-up occupies one of the ~5 entries 448 MiB holds. That entry is
    the most widely reusable one there is -- its prefix is shared by every
    prompt -- but it is still an entry that a full question could have used.

RAG_WARMUP=0 turns it off.
"""

from __future__ import annotations

import os
import threading
import time

import requests

from rag.config import EMBED_SERVER_URL, LLM_SERVER_URL
from rag.llm_client import STATIC_PROMPT_PREFIX, SYSTEM_PROMPT

ENABLED = os.environ.get("RAG_WARMUP", "1").strip() != "0"

# Long enough for the Pi to prefill ~370 tokens (~12 s measured) with room to
# spare, short enough that a wedged server does not leave a thread parked for
# the life of the process.
_TIMEOUT = 180.0

# The servers are usually started from the same script moments earlier, so the
# first attempt often lands before the model has finished loading. Retry for
# about a minute, then give up quietly -- this is an optimization, and a webui
# that refuses to come up because a warm-up failed would be a worse trade than
# the 12 seconds it saves.
_RETRIES = 6
_RETRY_DELAY = 10.0


def _warm_llm(server_url: str) -> dict:
    """Send the fixed prompt head and return llama-server's own timings.

    max_tokens 1 rather than 0: the point is the prefill, and the single
    sampled token is thrown away, but llama.cpp treats a zero budget as a
    request to generate until the context is full.
    """
    response = requests.post(
        f"{server_url.rstrip('/')}/chat/completions",
        json={
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                # Not a question -- the literal opening of every retrieval
                # prompt, cut off exactly where the retrieved text would begin.
                {"role": "user", "content": STATIC_PROMPT_PREFIX},
            ],
            "max_tokens": 1,
            "temperature": 0.0,
        },
        timeout=_TIMEOUT,
    )
    response.raise_for_status()
    return response.json().get("timings") or {}


def _warm_embed(server_url: str) -> None:
    """Touch the embedding server so the first query does not find it cold.

    Worth far less than the LLM warm-up -- a query embeds in one short forward
    pass -- but it costs one small request and it is the server retrieval calls
    first, so a misconfigured address surfaces here instead of mid-question.
    """
    response = requests.post(
        f"{server_url.rstrip('/')}/embeddings",
        json={"input": ["warmup"]},
        timeout=30.0,
    )
    response.raise_for_status()


def warm(llm_server_url: str = LLM_SERVER_URL,
         embed_server_url: str = EMBED_SERVER_URL,
         log=print) -> None:
    """Warm both servers, retrying while they are still loading.

    Reports the prefilled token count rather than just "done": the number is
    the whole point, and a warm-up that prefilled far fewer tokens than
    expected means STATIC_PROMPT_PREFIX no longer matches what the pipeline
    sends -- which is exactly the drift that would otherwise be silent.
    """
    for attempt in range(1, _RETRIES + 1):
        try:
            timings = _warm_llm(llm_server_url)
            prompt_n = timings.get("prompt_n")
            prompt_ms = timings.get("prompt_ms")
            if prompt_n and prompt_ms:
                log(f"  warmup: {prompt_n} tokens prefilled in "
                    f"{prompt_ms / 1000:.1f}s ({prompt_n / (prompt_ms / 1000):.1f} tok/s)",
                    flush=True)
            else:
                # Any other OpenAI-compatible backend omits `timings`.
                log("  warmup: llm ready", flush=True)
            break
        except Exception as e:
            if attempt == _RETRIES:
                log(f"  warmup: skipped ({e})", flush=True)
                return
            time.sleep(_RETRY_DELAY)

    try:
        _warm_embed(embed_server_url)
    except Exception as e:
        log(f"  warmup: embed skipped ({e})", flush=True)


def warm_in_background(llm_server_url: str = LLM_SERVER_URL,
                       embed_server_url: str = EMBED_SERVER_URL,
                       log=print) -> threading.Thread | None:
    """Start warm() on a daemon thread, or return None when disabled.

    Daemon so that Ctrl-C during the ~12 s prefill still exits immediately;
    there is nothing to finish, and the server keeps the KV either way.
    """
    if not ENABLED:
        return None
    thread = threading.Thread(
        target=warm,
        args=(llm_server_url, embed_server_url, log),
        name="rag-warmup",
        daemon=True,
    )
    thread.start()
    return thread
