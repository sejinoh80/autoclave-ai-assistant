"""Per-query wall-clock breakdown.

One end-to-end number cannot tell you what to fix. On the Raspberry Pi target a
query costs roughly a minute and a half, and the three plausible causes call for
three different fixes:

  * prompt processing (prefill) dominates -> shrink the prompt, or make the
    matmul faster (build flags, quantization format)
  * token generation dominates      -> shrink the *answer*, or the model
  * retrieval dominates             -> the index or the embedding server

Prefill and decode are not separable from the client's total, so this module
records the two events that split them -- when the request went out and when the
first content token came back -- and, when llama-server reports its own
`timings` block, keeps the server's token counts alongside. Tokens/second is the
number that survives a change of question; seconds is not.

Timings are diagnostic only: nothing in the pipeline reads them back, so an
instrumented run answers exactly the same as an uninstrumented one.
"""

from __future__ import annotations

import time
from contextlib import contextmanager


class Timeline:
    """Accumulates named stage durations for a single query."""

    def __init__(self) -> None:
        self.stages: dict[str, float] = {}
        # llama-server's own accounting (prompt_n, prompt_ms, predicted_n,
        # predicted_ms, ...). Absent if the server build does not send it.
        self.server: dict[str, float] = {}
        self._started = time.perf_counter()

    @contextmanager
    def stage(self, name: str):
        """Time a block. Re-entering the same name accumulates."""
        start = time.perf_counter()
        try:
            yield
        finally:
            self.stages[name] = self.stages.get(name, 0.0) + (time.perf_counter() - start)

    def add(self, name: str, seconds: float) -> None:
        self.stages[name] = self.stages.get(name, 0.0) + seconds

    def record_server_timings(self, payload: dict) -> None:
        """Keep llama-server's `timings` block if this response carries one."""
        timings = payload.get("timings")
        if isinstance(timings, dict):
            self.server.update(timings)

    @property
    def total(self) -> float:
        return time.perf_counter() - self._started

    def as_dict(self) -> dict:
        out: dict = {
            "total": round(self.total, 3),
            "stages": {k: round(v, 3) for k, v in self.stages.items()},
        }
        # prompt_per_second / predicted_per_second are what a build-flag or
        # quantization change actually moves; seconds also move with the
        # question, so both are reported.
        if self.server:
            out["server"] = {
                k: self.server[k]
                for k in (
                    "prompt_n", "prompt_ms", "prompt_per_second",
                    "predicted_n", "predicted_ms", "predicted_per_second",
                    "cache_n",
                )
                if k in self.server
            }
        return out
