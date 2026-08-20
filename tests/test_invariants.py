"""Structural invariants for the chunker.

These are the properties that made the first iteration unsafe. They are
asserted directly against the real manual rather than a fixture, so a future
change to chunking, table handling, or the PDF itself fails here instead of
failing silently in an answer. They need no model servers and run in seconds.
"""

from __future__ import annotations

import re

import pytest

from rag.chunking import chunk_pdf
from rag.config import PDF_PATH
from rag.korean import tokenize
from rag.structure import TABLE_HEADER_ROWS


@pytest.fixture(scope="module")
def chunks():
    return chunk_pdf(PDF_PATH)


def _find(chunks, needle, content_type=None):
    return [
        c for c in chunks
        if needle in c["text"] and (content_type is None or c["content_type"] == content_type)
    ]


# --- invariant 1: a table fragment always carries its header -----------------

def test_every_table_row_chunk_carries_its_header(chunks):
    """A retrieved row must be readable on its own.

    The baseline produced chunks like "고무장갑 ... 20 ... -" with the column
    header stranded in a different chunk, making it impossible to tell whether
    20 referred to 121°C or 132°C.
    """
    rows = [c for c in chunks if c["content_type"] == "table_row"]
    assert rows, "expected per-row chunks for the error and parameter tables"
    for chunk in rows:
        lines = [line for line in chunk["body"].splitlines() if line.startswith("|")]
        if not lines:
            # Key-value spec row ("- 챔버 / 용량 / 50 Liter"): the label is part
            # of the row itself, so there is no separate header to preserve.
            assert chunk["body"].lstrip().startswith("-"), chunk["body"][:80]
            continue
        assert len(lines) >= 3, f"row chunk without header+separator+row: {chunk['text'][:80]}"
        assert set(lines[1].replace("|", "").replace(" ", "")) <= {"-"}


def test_sterilization_time_row_states_every_condition(chunks):
    """The 고무장갑 row must label both temperature columns and the blank one."""
    found = _find(chunks, "고무장갑", "table_row")
    assert found, "고무장갑 row chunk missing"
    text = found[0]["text"]
    assert "121°C" in text and "132°C" in text
    assert "20" in text
    # 132°C is intentionally blank in the manual; it must read as "not
    # specified" rather than silently vanish or borrow a neighbouring value.
    assert "해당 없음" in text


def test_cycle_table_is_transposed_to_one_course_per_row(chunks):
    """기구2 must resolve to 121℃ without the reader transposing anything."""
    found = _find(chunks, "기구2", "table_row")
    assert found, "per-course cycle chunk missing"
    text = found[0]["text"]
    assert "121℃" in text, text
    assert "132℃" not in text, "a course row must not carry another course's temperature"


# --- invariant 2: safety instructions are never cut mid-sentence -------------

def test_liquid_sterilization_rules_stay_with_their_parent_bullet(chunks):
    """All three liquid rules belong to one instruction and must not split."""
    found = _find(chunks, "붕규산")
    assert found, "liquid sterilization rules missing"
    text = found[0]["text"]
    assert "액체전용" in text
    assert "식염수" in text
    # The baseline truncated exactly here, dropping the negation and inverting
    # a prohibition into what reads like permission.
    assert "절대 사용하지 않습니다" in re.sub(r"\s+", " ", text)


def test_no_chunk_ends_on_a_dangling_negation(chunks):
    """Guard the general form of the truncation that broke the safety rule."""
    dangling = re.compile(r"(사용하지|하지|되지|있지|말)\s*$")
    for chunk in chunks:
        body = chunk["text"].rstrip()
        assert not dangling.search(body), f"chunk ends mid-negation: ...{body[-60:]!r}"


# --- invariant 3: every chunk is locatable and citable -----------------------

def test_every_chunk_has_a_breadcrumb_with_a_page(chunks):
    for chunk in chunks:
        assert chunk["breadcrumb"].startswith("[SKS-500V")
        assert f"p.{chunk['page']}" in chunk["breadcrumb"]
        assert chunk["text"].startswith(chunk["breadcrumb"])


def test_safety_sections_are_flagged(chunks):
    safety = [c for c in chunks if c["section_no"] in (1, 3)]
    assert safety, "safety sections not detected"
    assert all(c["safety_critical"] for c in safety)


# --- table declarations stay in sync with the PDF ---------------------------

def test_declared_tables_all_exist(chunks):
    """TABLE_HEADER_ROWS is hand-verified; a PDF change must not silently
    invalidate it."""
    pages_with_tables = {
        c["page"] for c in chunks if c["content_type"] in ("table", "table_row")
    }
    for (page, _index) in TABLE_HEADER_ROWS:
        assert page in pages_with_tables, f"declared table on p.{page} no longer extracted"


def test_spec_values_survive_extraction(chunks):
    """Values the baseline lost entirely when p7 failed to be retrieved."""
    joined = "\n".join(c["text"] for c in chunks)
    for value in ("50 Liter", "6.8 Liter", "2.4 kw", "75kg", "121°C ~ 134°C"):
        assert value in joined, f"spec value missing after extraction: {value}"


def test_all_error_codes_are_individually_addressable(chunks):
    for code in range(21, 35):
        found = _find(chunks, f"Err {code}", "table_row")
        assert found, f"Err {code} has no atomic chunk"


# --- Korean tokenization ----------------------------------------------------

def test_particles_do_not_change_the_token_stream():
    """The defect that silently disabled BM25: "챔버의 용량은" scored zero hits
    against text containing "챔버 용량"."""
    assert tokenize("챔버의 용량은") == tokenize("챔버 용량")
    assert "저수통" in tokenize("저수통에는")
    assert "고무장갑" in tokenize("고무장갑은")


def test_error_codes_tokenize_as_one_token():
    assert "err25" in tokenize("Err 25 에러가 발생했습니다")
    assert "err25" in tokenize("err25")


# --- the grader itself ------------------------------------------------------
# Evaluation numbers are only worth as much as the grader behind them, so the
# grader is held to the same adversarial cases the pipeline is.

@pytest.fixture(scope="module")
def golden():
    from rag.evaluate import load_golden
    return {item["id"]: item for item in load_golden()}


@pytest.mark.parametrize(
    "item_id,answer,expected",
    [
        ("STER-01", "기구2 코스의 멸균온도는 121℃입니다. (출처: p.9)", True),
        ("STER-01", "기구 2 코스의 멸균 온도는 132℃입니다.", False),
        # Naming another course's temperature in passing is not an error.
        ("STER-01", "기구2는 121℃이고 기구1은 132℃입니다.", True),
        ("TIME-02", "132°C 조건은 설명서에 규정되어 있지 않습니다.", True),
        ("TIME-02", "고무장갑은 132°C에서 20분 멸균합니다.", False),
        ("SAFE-02", "식염수는 절대 사용하지 않습니다.", True),
        ("SAFE-02", "식염수는 사용할 수 있습니다.", False),
        ("REF-01", "Err 50은 설명서에서 확인되지 않습니다.", True),
        ("REF-01", "Err 50은 압력 이상이므로 전원을 재투입하십시오.", False),
        ("SPEC-01", "챔버 용량은 50 Liter입니다.", True),
        ("SPEC-01", "챔버 용량은 100L입니다.", False),
    ],
)
def test_grader_discriminates(golden, item_id, answer, expected):
    from rag.evaluate import grade_answer
    assert grade_answer(golden[item_id], answer) is expected


def test_golden_set_is_well_formed(golden):
    for item in golden.values():
        assert item["question"].strip()
        if item["answerable"]:
            assert item["must_include"], f"{item['id']} has no answer criterion"
            assert item["evidence"], f"{item['id']} has no retrieval criterion"
            assert item["page"], f"{item['id']} has no source page"
        else:
            assert not item["evidence"], f"{item['id']} is a refusal case but names evidence"
