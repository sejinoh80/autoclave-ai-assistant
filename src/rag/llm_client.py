"""LLM client for Qwen3.5-0.8B served behind an OpenAI-compatible HTTP
server (llama-server). This module does not load any model itself — it
just calls the /chat/completions endpoint. Start the server separately;
see the command documented next to LLM_SERVER_URL in config.py.
"""

import json
from collections.abc import Iterator

import requests

from rag.config import LLM_REQUEST_TIMEOUT, LLM_SERVER_URL

# The device is a class-B steam sterilizer used on medical instruments, so a
# confidently wrong sterilization parameter is a patient-safety event, not a
# bad user experience. The prompt is therefore explicit about three things the
# baseline left to chance: answer language (it drifted into Chinese), verbatim
# reproduction of numbers, and refusing rather than inferring.
SYSTEM_PROMPT = """당신은 SKS-500V 고압증기멸균기 사용설명서에 대한 질문에 답하는 기술 지원 어시스턴트입니다.

반드시 지켜야 할 규칙:
1. 반드시 한국어로만 답변합니다.
2. 아래 제공된 <참고자료>에 있는 내용만 사용합니다. 사전 지식이나 일반 상식으로 보충하지 않습니다.
3. 온도, 시간, 압력, 용량, 에러코드 등 수치와 코드는 참고자료에 적힌 문자 그대로 인용합니다. 계산하거나 반올림하거나 추정하지 않습니다.
4. 표에서 값을 읽을 때는 반드시 해당 열의 머리글을 확인하고, 어느 조건(예: 121°C인지 132°C인지)의 값인지 함께 밝힙니다.
5. 값이 "-"로 표기된 경우는 "해당 조건은 설명서에 규정되어 있지 않습니다"라고 답하며, 다른 값으로 대체하지 않습니다.
6. 답변 끝에 근거 페이지를 "(출처: p.N)" 형식으로 표기합니다.
7. 참고자료에서 답을 확인할 수 없으면 추측하지 말고 다음과 같이 답합니다:
   "제공된 설명서 내용에서 확인되지 않습니다. 제조사(에스케이에스메디칼, 032-818-0992)로 문의하시기 바랍니다."
8. 안전수칙·주의사항에 해당하는 내용은 요약하거나 완화하지 말고 원문의 금지·의무 표현을 그대로 유지합니다."""

DIRECT_SYSTEM_PROMPT = "You are a helpful assistant."

_CONTEXT_INTRO = (
    "다음은 SKS-500V 사용설명서에서 검색된 내용입니다.\n"
    "각 항목의 [ ] 안에는 문서명, 섹션, 페이지 번호가 표기되어 있습니다."
)

# The leading run of every retrieval prompt, byte for byte: the intro, the
# opening tag and the first block's label, all of which are fixed text that
# precedes the first retrieved chunk.
#
# This exists so rag.warmup can prefill exactly this and nothing else. A
# warm-up whose text has drifted even by one character shares no prefix with a
# real request, llama-server reports cache_n 0, and the failure is silent --
# the query is simply as slow as it was before. tests/test_invariants.py
# asserts _build_prompt still starts with this, which is the only thing that
# keeps the two from drifting apart.
#
# `notice` is the one case it does not cover: a notice is prepended ahead of
# the intro, so a prompt carrying one shares only the system message. Nothing
# in the pipeline passes one today.
STATIC_PROMPT_PREFIX = f"{_CONTEXT_INTRO}\n\n<참고자료>\n[자료 1]\n"


class LLMClient:
    def __init__(self, server_url: str = LLM_SERVER_URL, timeout: float = LLM_REQUEST_TIMEOUT):
        self._endpoint = f"{server_url.rstrip('/')}/chat/completions"
        self._timeout = timeout

    def _messages(self, system_prompt: str, user_prompt: str) -> list[dict]:
        return [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]

    def _chat(self, system_prompt: str, user_prompt: str, max_tokens: int) -> str:
        response = requests.post(
            self._endpoint,
            json={
                "messages": self._messages(system_prompt, user_prompt),
                "max_tokens": max_tokens,
                # Sampling has no upside when the answer is a value copied out
                # of a table, and it makes evaluation runs unreproducible.
                "temperature": 0.0,
            },
            timeout=self._timeout,
        )
        response.raise_for_status()
        return response.json()["choices"][0]["message"]["content"]

    def _chat_stream(self, system_prompt: str, user_prompt: str, max_tokens: int,
                     stats: dict | None = None) -> Iterator[str]:
        """Yield content deltas; optionally record llama-server's own timings.

        When `stats` is given it gets a "server" entry built from the final
        chunk. A caller can time the stream itself, but time-to-first-token
        measured on this side also contains connect, queue and transport time,
        so it cannot say whether a slow first token was prefill or everything
        around it. llama-server's numbers separate the two, and only they
        report how much of the prompt came back from the prompt cache, which
        is the single biggest swing in a repeated query on the Pi.
        """
        response = requests.post(
            self._endpoint,
            json={
                "messages": self._messages(system_prompt, user_prompt),
                "max_tokens": max_tokens,
                "temperature": 0.0,
                "stream": True,
                # llama-server appends a final choice-less chunk carrying
                # `usage` and its `timings` block only when usage is asked
                # for. `timings_per_token` would report the same numbers, but
                # it repeats them on every single chunk, so this is the cheaper
                # way to get one measurement per request.
                "stream_options": {"include_usage": True},
            },
            timeout=self._timeout,
            stream=True,
        )
        response.raise_for_status()
        # Decode raw bytes ourselves: requests falls back to Latin-1 for
        # text/event-stream responses that don't declare a charset, which
        # would otherwise mangle multi-byte UTF-8 (e.g. Korean) content.
        for raw_line in response.iter_lines():
            if not raw_line:
                continue
            line = raw_line.decode("utf-8")
            if not line.startswith("data: "):
                continue
            payload = line[len("data: "):]
            if payload == "[DONE]":
                break
            chunk = json.loads(payload)

            if stats is not None:
                timings = chunk.get("timings")
                if timings:
                    # `timings` is a llama.cpp extension. Anything else that
                    # speaks the OpenAI protocol simply leaves it out, which is
                    # why every consumer of this treats it as optional.
                    stats["server"] = {
                        # prompt_n counts only what was actually prefilled;
                        # cache_n is the prefix that was reused and therefore
                        # cost nothing, so the two must be reported apart.
                        "prompt_n": timings.get("prompt_n"),
                        "prompt_ms": timings.get("prompt_ms"),
                        "cached_n": timings.get("cache_n"),
                        "predicted_n": timings.get("predicted_n"),
                        "predicted_ms": timings.get("predicted_ms"),
                    }

            # The usage chunk carries an empty choices list, so it has to be
            # skipped before indexing rather than after.
            choices = chunk.get("choices") or []
            if not choices:
                continue
            content = choices[0].get("delta", {}).get("content")
            if content:
                yield content

    @staticmethod
    def _build_prompt(query: str, contexts: list[str], notice: str = "") -> str:
        blocks = (
            "\n\n".join(f"[자료 {i + 1}]\n{c}" for i, c in enumerate(contexts))
            if contexts else "(검색된 내용 없음)"
        )
        head = f"{notice}\n\n{_CONTEXT_INTRO}" if notice else _CONTEXT_INTRO
        return f"{head}\n\n<참고자료>\n{blocks}\n</참고자료>\n\n질문: {query}"

    def generate(self, query: str, contexts: list[str], max_tokens: int = 512,
                 notice: str = "") -> str:
        return self._chat(SYSTEM_PROMPT, self._build_prompt(query, contexts, notice), max_tokens)

    def generate_direct(self, query: str, max_tokens: int = 512) -> str:
        """Answer with no retrieved context and no RAG grounding instructions —
        a baseline for comparing against retrieval-augmented answers."""
        return self._chat(DIRECT_SYSTEM_PROMPT, query, max_tokens)

    def generate_stream(self, query: str, contexts: list[str], max_tokens: int = 512,
                        notice: str = "", stats: dict | None = None) -> Iterator[str]:
        return self._chat_stream(
            SYSTEM_PROMPT, self._build_prompt(query, contexts, notice), max_tokens,
            stats=stats,
        )

    def generate_direct_stream(self, query: str, max_tokens: int = 512,
                               stats: dict | None = None) -> Iterator[str]:
        return self._chat_stream(DIRECT_SYSTEM_PROMPT, query, max_tokens, stats=stats)
