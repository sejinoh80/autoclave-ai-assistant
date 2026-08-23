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


# --- deterministic answers (rag.templates) ----------------------------------
# These queries never reach the model, so nothing downstream can catch a
# mistake in them. They are held to the manual's own text instead.

@pytest.fixture(scope="module")
def manual_db():
    from rag import db
    from rag.config import DB_PATH

    conn = db.get_connection(DB_PATH)
    yield conn
    conn.close()


def _template(conn, query):
    from rag import templates

    def load(chunk_id):
        row = conn.execute(
            "SELECT id, page, text FROM chunks WHERE id = ?", (chunk_id,)
        ).fetchone()
        return None if row is None else {"id": row[0], "page": row[1], "text": row[2]}

    return templates.template_answer(conn, query, load)


def test_error_code_lookup_survives_korean_particles():
    """The defect this mirrors is the one _MODEL_RE already had: a trailing \\b
    finds no boundary between "25" and "는", so exact fault-code lookup was off
    for every naturally-typed question."""
    from rag.search import error_codes_in

    assert error_codes_in("Err 25는 어떤 경우에 발생하나요?") == ["Err 25"]
    assert error_codes_in("err25가 떴어요") == ["Err 25"]
    assert error_codes_in("에러 30의 조치방법") == ["Err 30"]
    assert error_codes_in("Err 32 이상 원인과 조치 방법") == ["Err 32"]
    # Distinct codes, in order, so a comparison is recognizable as one.
    assert error_codes_in("Err 25와 Err 27의 차이는?") == ["Err 25", "Err 27"]
    # A bare number is not a code.
    assert error_codes_in("2025년 점검 주기는?") == []
    assert error_codes_in("500ml 용액의 멸균시간") == []


def test_error_code_tokenization_matches_the_stored_index(manual_db):
    """tokenize() feeds both the FTS index and every query. Changing it without
    re-ingesting silently disables the BM25 half, so the two are compared
    directly against what manual.db actually holds."""
    from rag.korean import to_search_text

    for chunk_id, text in manual_db.execute("SELECT id, text FROM chunks"):
        stored = manual_db.execute(
            "SELECT search_text FROM fts_chunks WHERE rowid = ?", (chunk_id,)
        ).fetchone()
        assert stored is not None
        assert stored[0] == to_search_text(text), f"chunk {chunk_id} would need a re-ingest"


def test_template_answers_quote_the_row_verbatim(manual_db):
    """Every cell of the row must reach the answer unchanged. This path has no
    model to blame for a dropped clause: whatever it drops is simply gone."""
    from rag.templates import _fields

    result = _template(manual_db, "Err 29 에러의 원인과 조치방법은?")
    assert result is not None
    answer, chunk = result
    fields = _fields(chunk["text"])
    labels = list(fields)
    # The first column identifies the row, so its value is the answer's title
    # line and its header ("코드") is not restated.
    assert answer.startswith(fields[labels[0]] + "\n")
    for label in labels[1:]:
        assert label in answer
        for part in (piece.strip() for piece in fields[label].split("•")):
            assert not part or part in answer
    assert "(출처: p.11)" in answer


def test_every_error_code_renders_as_a_template_answer(manual_db):
    for code in range(21, 35):
        result = _template(manual_db, f"Err {code} 에러의 원인과 조치방법은?")
        assert result is not None, f"Err {code} has no deterministic answer"
        answer, _ = result
        assert answer.startswith(f"Err {code}\n")
        assert "(출처: p." in answer


def test_unspecified_cells_are_never_filled_in(manual_db):
    """The 액체 course has no drying time; the manual prints "-". Substituting a
    neighbouring course's 30분 is the failure system-prompt rule 5 exists to
    prevent, and it must not come back through this path."""
    from rag.templates import NOT_SPECIFIED

    result = _template(manual_db, "액체 코스의 건조시간은 얼마인가요?")
    assert result is not None
    answer, _ = result
    assert NOT_SPECIFIED in answer
    assert re.search(r"건조시간:\s*\d", answer) is None


def test_template_declines_questions_the_row_does_not_answer(manual_db):
    """The guard that matters. Each of these names a code or a course, so the
    lookup succeeds -- but the row is not the answer, and emitting it would
    look like one. Falling through costs latency; answering costs correctness.
    """
    declined = [
        # Two codes: neither row answers a comparison on its own.
        "Err 25와 Err 27의 차이는?",
        # Answered on p10 (에러 발생 시 절차), not by the Err 25 row.
        "Err 25 발생 후 도어를 열어도 되나요?",
        "Err 25가 뜨면 서비스 기사를 불러야 하나요?",
        # A course named without asking for one of its parameters.
        "액체를 멸균할 때 지켜야 할 수칙은?",
        "기구1과 기구2의 차이는?",
        # No such code in the table.
        "Err 50은 무슨 뜻인가요?",
    ]
    for query in declined:
        assert _template(manual_db, query) is None, query


def test_template_answers_pass_the_golden_set(manual_db):
    """Whatever this path answers, it answers instead of the model -- so it is
    graded by the same grader, on the same items, with no model running."""
    from rag.evaluate import grade_answer, load_golden

    graded = 0
    for item in load_golden():
        result = _template(manual_db, item["question"])
        if result is None:
            continue
        graded += 1
        assert grade_answer(item, result[0]), item["id"]
    assert graded >= 12, f"deterministic path covered only {graded} golden-set items"


def test_cross_device_questions_never_reach_a_template(manual_db):
    """A foreign model number is refused before anything else runs. Rendering
    this manual's Err 25 row for an SKS-1000V question would be exactly the
    cross-device substitution the refusal exists to prevent."""
    from rag.pipeline import RAGPipeline

    query = "SKS-1000V의 Err 25는 무슨 뜻인가요?"
    assert RAGPipeline._cross_device_refusal(query) is not None


# --- the warm-up prefix must stay a prefix of the real prompt ----------------

def test_warmup_prefix_is_a_real_prompt_prefix():
    """rag.warmup prefills STATIC_PROMPT_PREFIX so the first question does not
    have to. That only works while it is character-for-character the opening of
    what _build_prompt actually sends: llama-server reuses the longest common
    prefix, so one changed character reduces the reuse to the system message
    and the warm-up quietly stops paying for itself. Nothing in an answer
    changes when that happens -- only the clock -- which is exactly why it
    needs a test rather than a reviewer.
    """
    from rag.llm_client import STATIC_PROMPT_PREFIX, LLMClient

    prompt = LLMClient._build_prompt(
        "기구2 코스의 멸균온도는?",
        ["[SKS-500V ... | p.9]\n| 구분 | 멸균온도 |\n| --- | --- |\n| (기구2) | 121℃ |",
         "[SKS-500V ... | p.9]\n두 번째 자료"],
    )
    assert prompt.startswith(STATIC_PROMPT_PREFIX)
    # And it must reach past the system message into the user turn, or there is
    # nothing to gain over what consecutive queries already share for free.
    assert len(STATIC_PROMPT_PREFIX) > 40


def test_warmup_sends_the_same_system_prompt_the_pipeline_does():
    """The system message is the larger half of the shared prefix (314 of the
    ~370 fixed tokens), so the warm-up has to send the pipeline's own constant
    rather than a copy of it."""
    from rag import llm_client, warmup

    assert warmup.SYSTEM_PROMPT is llm_client.SYSTEM_PROMPT
    assert warmup.STATIC_PROMPT_PREFIX is llm_client.STATIC_PROMPT_PREFIX
