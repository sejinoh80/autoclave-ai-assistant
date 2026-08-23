"""Deterministic answers for the questions whose answer is one table row.

Some questions do not need a language model at all. "Err 32 원인과 조치는?"
names a fault code, rag.search resolves that code to exactly one row, and the
row already carries the four labelled fields the question asks for:

    | 코드 | 고장원인 | 발생내용 | 조치방법 |
    | Err 32 | 챔버 온도센서 이상 | 챔버 온도센서 단선 / 단락일 경우 | • ... |

Turning that into Korean prose is copying, not reasoning, and on the Raspberry
Pi 4 target the copying costs about 48 seconds of decode (200 tokens at
4.2 tok/s). The server's prompt cache cannot touch it: it removes prefill, not
generation. Rendering the row directly costs a sub-millisecond sqlite lookup,
needs no embedding round trip, and reaches neither model server.

Accuracy is not the trade here. Measured on the golden set, this path fires on
12 of 74 items and all 12 are graded correct -- the same score the model gets,
from answers that cannot drift: two of the model's currently-passing answers
contradict themselves in prose ("포1 코스에 대한 정보는 없습니다" immediately
before quoting the value; an Err 26 answer that appends "규정되어 있지
않습니다" to a value it just stated). A copied cell has no room for either.

The whole design question is therefore not "is the row right" but "is the row
what was asked for". Two guards decide that, and both fail closed -- when they
are unsure the query goes to the model, which costs latency, never accuracy:

  1. The query must name exactly one code or course. "Err 25와 Err 27의
     차이는?" is not answered by either row alone.
  2. Every content word of the query must already appear in the row. This is
     what separates "Err 25 발생 시 조치는?" (answerable: 발생, 조치 are the
     row's own column headers) from "Err 25 발생 후 도어를 열어도 되나요?",
     which introduces 도어 -- a word the Err 25 row does not contain, because
     the manual answers that question somewhere else entirely.

Guard 2 is deliberately blunt and rejects some answerable questions: "Err 24
에러가 발생했을 때 챔버에 물품을 얼마나 적재해야 하나요?" is answered by the
row's 조치방법 cell, but says 물품 where the manual says 피 멸균물, so it falls
through to the model. That is the intended direction of the error.
"""

from __future__ import annotations

import sqlite3

from rag.korean import tokenize
from rag.search import (
    cycle_course_search,
    error_code_search,
    error_codes_in,
    strip_identifiers,
)

# Wording of system-prompt rule 5, kept identical here: a cell printed as "-"
# means the manual does not specify that condition, and must never be filled in
# from a neighbouring column.
NOT_SPECIFIED = "설명서에 규정되어 있지 않습니다"

# Question vocabulary that asks *about* a row without naming anything in it.
# Deliberately short: the words that would normally have to be listed here
# (코드, 고장, 원인, 발생, 내용, 조치, 방법 ...) are the tables' own column
# headers, so they are already part of the row and need no exemption. What is
# left is the formulaic scaffolding of a question.
_QUESTION_TOKENS = frozenset({
    "에러", "오류", "코스", "사이클",
    "의미", "뜻", "무엇", "뭐", "얼마", "몇", "도",
    "때", "경우", "상황", "이유", "대처", "해결", "처리",
    "알리", "뜨", "나오", "표시", "되", "하", "수", "것", "좀",
})


def _row_lines(text: str) -> list[str]:
    return [line for line in text.splitlines() if line.startswith("|")]


def _fields(text: str) -> dict[str, str]:
    """Column header -> cell, for a one-row Markdown table.

    Returns an empty mapping for anything that is not header + separator +
    row, which is the shape rag.chunking guarantees for a `table_row` chunk of
    a column-headed table. Key-value rows (the spec table) have no separate
    header and are left to the model.
    """
    lines = _row_lines(text)
    if len(lines) < 3:
        return {}

    def cells(line: str) -> list[str]:
        return [cell.strip() for cell in line.strip().strip("|").split("|")]

    header, values = cells(lines[0]), cells(lines[2])
    if len(header) != len(values) or len(header) < 2:
        return {}
    if not all(header):
        return {}
    return dict(zip(header, values))


def _body(text: str) -> str:
    """The chunk without its breadcrumb line.

    The breadcrumb names the document and the section ("9. 고장내역 및
    처리방법"), so leaving it in would let section vocabulary satisfy the
    containment guard for a question the row itself does not answer.
    """
    _, _, body = text.partition("\n")
    return body


def _is_about_this_row(query: str, row_text: str) -> bool:
    """True when the query introduces no content word the row does not have.

    Both sides go through the same Korean morpheme normalization used by the
    BM25 index, so "적재해야" matches the row's "적재하여" and a question is not
    rejected over an inflection.
    """
    row_tokens = set(tokenize(_body(row_text)))
    return all(
        token in row_tokens or token in _QUESTION_TOKENS
        for token in tokenize(strip_identifiers(query))
    )


def _render_cell(value: str) -> list[str]:
    """The cell as answer lines, verbatim.

    Only the bullet layout changes: the manual's 조치방법 cells hold several
    numbered actions run together on one line, and each is a separate
    instruction. Nothing is reworded, dropped or summarized -- safety wording
    has to survive this path exactly as invariant 2 requires it to survive
    chunking.
    """
    if value in ("", "-"):
        return [f"{NOT_SPECIFIED} (설명서 표기: -)"]
    parts = [part.strip() for part in value.split("•") if part.strip()]
    if len(parts) > 1:
        return [f"• {part}" for part in parts]
    return parts or [value]


def render(chunk: dict) -> str | None:
    """Render one table-row chunk as an answer, or None if it is not one."""
    fields = _fields(chunk["text"])
    if not fields:
        return None

    labels = list(fields)
    lines = [fields[labels[0]]]
    for label in labels[1:]:
        rendered = _render_cell(fields[label])
        if len(rendered) == 1:
            lines.append(f"- {label}: {rendered[0]}")
        else:
            lines.append(f"- {label}:")
            lines.extend(f"  {line}" for line in rendered)
    lines.append(f"(출처: p.{chunk['page']})")
    return "\n".join(lines)


def exact_row_id(conn: sqlite3.Connection, query: str) -> int | None:
    """The single row that answers this query outright, if there is one.

    None means "not decidable here" -- the caller falls back to retrieval and
    the model. Every ambiguity resolves this way.
    """
    codes = error_codes_in(query)
    if codes:
        if len(codes) > 1:
            # A comparison. Either row on its own would answer half the
            # question while looking like a whole answer.
            return None
        ids = error_code_search(conn, query)
    else:
        # cycle_course_search already returns nothing when the query names
        # several courses, or when it asks about a course without asking for
        # one of its parameters.
        ids = cycle_course_search(conn, query)

    if len(ids) != 1:
        return None
    return ids[0]


def template_answer(conn: sqlite3.Connection, query: str,
                    load_chunk) -> tuple[str, dict] | None:
    """Answer from one table row, or None to leave the query to the model.

    `load_chunk` takes a chunk id and returns the chunk dict, so this module
    does not need its own copy of the row-loading SQL.
    """
    row_id = exact_row_id(conn, query)
    if row_id is None:
        return None
    chunk = load_chunk(row_id)
    if chunk is None or not _is_about_this_row(query, chunk["text"]):
        return None
    answer = render(chunk)
    if answer is None:
        return None
    return answer, chunk
