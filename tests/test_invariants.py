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


# --- P1: metadata, figures, deterministic routing --------------------------

def test_subsections_are_tracked(chunks):
    """Sections 8 and 10 each cover several distinct procedures; a chunk must
    say which one it came from."""
    found = {(c["section_no"], c["subsection"]) for c in chunks if c["subsection"]}
    for expected in [
        (8, "1) 사용 전 준비 및 주의사항"), (8, "2) 사용방법"), (8, "3) 시험 사이클 프로그램"),
        (10, "1) 보관방법"), (10, "2) 관리방법"), (10, "3) 자가점검"),
    ]:
        assert expected in found, f"subsection not tracked: {expected}"


def test_subsection_appears_in_the_breadcrumb(chunks):
    for chunk in chunks:
        if chunk["subsection"]:
            assert chunk["subsection"] in chunk["breadcrumb"]


def test_safety_narrative_is_typed_as_warning(chunks):
    """Prohibitions are structurally distinct from descriptive prose."""
    warnings = [c for c in chunks if c["content_type"] == "warning"]
    assert warnings, "no warning chunks produced"
    assert all(c["safety_critical"] for c in warnings)
    assert any("절대 사용하지 않습니다" in c["text"].replace("\n", " ") for c in warnings)


def test_image_only_content_is_indexed(chunks):
    """p14 extracts as 17 characters of text; without figure chunks the wiring
    diagram is unreachable at any chunk size."""
    figures = [c for c in chunks if c["content_type"] == "figure"]
    assert len(figures) >= 5
    joined = "\n".join(c["text"] for c in figures)
    for token in ("Main PCB", "Vacuum Pump", "Sol v/v", "DC 5~12V", "Thermostat", "SSR"):
        assert token in joined, f"wiring component missing: {token}"


def test_button_icons_are_resolved_to_names(chunks):
    """The operating procedure references buttons as inline icons, so the
    instructions extract with their subject missing."""
    joined = "\n".join(c["text"] for c in chunks if c["content_type"] == "figure")
    assert "재건조" in joined and "Enter 버튼" in joined
    assert "보위-딕" in joined and "포 버튼" in joined
    assert "진공누설" in joined and "기구 버튼" in joined


def test_figures_contain_no_unresolved_placeholders(chunks):
    """An earlier draft quoted the manual with its icons left as "[ ]"; the
    model copied the empty brackets straight into its answers."""
    for chunk in chunks:
        if chunk["content_type"] == "figure":
            assert "[ ]" not in chunk["text"], chunk["breadcrumb"]
            assert "○○" not in chunk["text"]


def test_drain_valve_sides_match_the_body_text(chunks):
    """Draining the wrong valve on a hot machine is a burn hazard, so the
    figure reading must agree with p11/p16."""
    joined = "\n".join(c["text"] for c in chunks if c["content_type"] == "figure")
    assert re.search(r"좌측[^\n]{0,40}챔버", joined)
    assert re.search(r"우측[^\n]{0,40}저수통", joined)


def test_foreign_model_queries_are_flagged():
    from rag.search import foreign_model
    assert foreign_model("SKS-1000V 챔버 용량은?") == "SKS-1000V"
    assert foreign_model("SKS 700V 사용법") is not None
    # Korean attaches particles straight onto the model number; an earlier
    # trailing \b meant every one of these slipped through undetected.
    assert foreign_model("SKS-700V의 히터 용량은?") == "SKS-700V"
    assert foreign_model("SKS-1000V로 멸균하면?") == "SKS-1000V"
    assert foreign_model("sks-1000v는?") is not None
    assert foreign_model("SKS-500V의 챔버 용량은?") is None
    assert foreign_model("SKS500V 사용법") is None
    assert foreign_model("챔버 용량은?") is None


def test_cross_device_questions_are_refused_without_the_model():
    """The model was given this as a prompt warning and answered "50 리터" for
    SKS-1000V anyway, so the refusal is decided before generation."""
    from rag.pipeline import RAGPipeline

    refusal = RAGPipeline._cross_device_refusal("SKS-1000V 모델의 챔버 용량은?")
    assert refusal and "SKS-1000V" in refusal and "SKS-500V" in refusal
    assert RAGPipeline._cross_device_refusal("챔버 용량은 몇 리터인가요?") is None


def test_course_routing_only_fires_on_parameter_questions():
    """A course name alone must not pin the p9 parameter row.

    "액체를 멸균할 때 지켜야 할 수칙은?" is answered on p3, and
    "액체 멸균 사이클은 어느 버튼으로?" is answered by the panel figure. Pinning
    the cycle row for either spends a context slot on the wrong page.
    """
    from rag import db
    from rag.config import DB_PATH
    from rag.search import cycle_course_search

    conn = db.get_connection(DB_PATH)
    try:
        assert cycle_course_search(conn, "기구2 코스의 멸균온도는?")
        assert cycle_course_search(conn, "포1 코스의 멸균시간은?")
        assert not cycle_course_search(conn, "액체를 멸균할 때 지켜야 할 수칙은?")
        assert not cycle_course_search(conn, "액체 멸균 사이클은 어느 버튼으로 설정하나요?")
        # A comparison names two courses; neither should be pinned.
        assert not cycle_course_search(conn, "기구1과 기구2의 차이는?")
    finally:
        conn.close()


# --- prompt packing must not weaken invariant 1 ------------------------------

def _row_chunk_texts(page: int) -> list[str]:
    from rag import db
    from rag.config import DB_PATH

    conn = db.get_connection(DB_PATH)
    try:
        return [
            row[0] for row in conn.execute(
                "SELECT text FROM chunks WHERE content_type='table_row' AND page=? "
                "ORDER BY id",
                (page,),
            )
        ]
    finally:
        conn.close()


def test_merged_sibling_rows_keep_header_and_every_value():
    """rag.context re-joins sibling rows to stop re-sending the same header on
    every query. It removes only repeated scaffolding, never a value.

    This is invariant 1 again, on the prompt side: if a merge ever dropped the
    header or a row, values would silently move under the wrong column -- the
    exact failure the chunker was built to prevent.
    """
    from rag.context import pack_contexts

    rows = _row_chunk_texts(9)
    assert len(rows) >= 4, "p.9 cycle table should have several rows"

    packed = pack_contexts(rows[:4], merge=True)
    assert len(packed) == 1, "rows of one table should merge into one block"
    block = packed[0]

    header = rows[0].split("\n")[1]
    assert block.count(header) == 1, "header kept exactly once"
    assert block.split("\n")[0].startswith("["), "breadcrumb still leads the block"
    for row in rows[:4]:
        values = row.split("\n")[3]
        assert values in block, f"value row lost by merging: {values}"
    assert len(block) < sum(len(r) for r in rows[:4]), "merging must save characters"


def test_merging_never_crosses_tables():
    """Two tables on different pages have different columns. Merging across
    them would put values under someone else's header."""
    from rag.context import pack_contexts

    mixed = [_row_chunk_texts(9)[0], _row_chunk_texts(11)[0], _row_chunk_texts(13)[0]]
    assert pack_contexts(mixed, merge=True) == mixed


def test_packing_is_a_no_op_for_non_row_chunks():
    """Prose, warnings and whole-table chunks must pass through untouched --
    including a warning, where invariant 2 forbids any reshaping."""
    from rag.context import pack_contexts

    texts = [
        "[문서 | p.3] 경고: 액체 멸균 시 밀폐용기를 사용하지 마십시오.",
        "[문서 | p.3] 경고: 도어를 강제로 열지 마십시오.",
    ]
    assert pack_contexts(texts, merge=True) == texts


def test_packing_disabled_returns_input_unchanged():
    """The default path must be byte-identical to the unpacked prompt, so
    enabling the flag is the only thing that can change an answer."""
    from rag.context import pack_contexts

    rows = _row_chunk_texts(9)[:4]
    assert pack_contexts(rows, merge=False) == rows
