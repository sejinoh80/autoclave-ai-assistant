"""Document structure map for the SKS-500V manual.

Two things live here:

1. Section detection -- the manual is organised as 13 numbered sections plus a
   quick-reference page. Knowing which section a chunk came from lets every
   chunk carry a breadcrumb ("9. 고장내역 및 처리방법"), which both improves
   embedding quality and lets the model cite where an answer came from.

2. Per-table header declarations -- how many leading rows of each table form
   its header. This is declared rather than inferred: a misread header row
   silently shifts every value by one column, which is precisely the class of
   error that produced a wrong sterilization temperature in the baseline. Each
   entry below was verified against the rendered PDF page.
"""

from __future__ import annotations

import re

DOC_TITLE = "SKS-500V 고압증기멸균기 사용설명서"
DEVICE_MODEL = "SKS-500V"
TOC_PAGE = 2
MANUFACTURER = "에스케이에스메디칼 주식회사"

# (page number, table index on that page) -> number of header rows.
# 0 marks a key-value spec table whose first column is itself the label.
TABLE_HEADER_ROWS: dict[tuple[int, int], int] = {
    (6, 0): 1,   # 외관 및 명칭: 번호 | 품명 | 기능
    (7, 0): 0,   # 규격 및 제원: key-value spec list
    (9, 0): 1,   # 멸균 사이클별 온도/시간
    (11, 0): 1,  # 고장내역: 코드 | 원인 | 내용 | 조치
    (12, 0): 1,  # 자가점검: 항목 | 주기 | 내용 | 비고
    (13, 0): 2,  # 멸균/건조시간: two-level header (121°C / 132°C under 최소멸균시간)
    (15, 0): 0,  # 품질보증서 제품정보: key-value
    (15, 1): 0,  # 품질보증서 구매자 기입란: key-value
    (15, 2): 0,  # 품질보증서 판매업체 기입란: key-value
}

# Tables whose rows are independently meaningful and therefore also emitted as
# atomic per-row chunks. An error code, a spec line, or one sterilization-time
# row is a self-contained fact a user asks about directly.
ROW_LEVEL_TABLES = {(6, 0), (7, 0), (9, 0), (11, 0), (12, 0), (13, 0)}

# Tables laid out with the entities across the columns instead of down the
# rows. The 멸균 사이클 table lists each course (액체/기구1/기구2/포1/포2) as a
# column and each parameter as a row, so reading "기구2 코스의 멸균온도" off it
# requires transposing -- a step a small model gets wrong, and did: it read
# 기구2 as 132℃ when the manual says 121℃. Transposing at index time turns
# every course into its own row, and therefore its own retrievable chunk.
TRANSPOSED_TABLES = {(9, 0)}

# Subsection headings: "1) 사용 전 준비 및 주의사항", "3) 자가점검". They carry
# real navigational meaning in sections 8 and 10, where one section covers
# several distinct procedures.
_SUBSECTION_RE = re.compile(r"^\s{0,8}(\d{1,2})\)\s*([^\n]{2,40})$")

_PAGE_MARKER_RE = re.compile(r"^\s*-\s*\d+\s*-\s*$", re.MULTILINE)
_HEADING_RE = re.compile(r"^\s*(\d{1,2})\s*\.\s*([가-힣A-Za-z][가-힣A-Za-z0-9 ()/]{1,30})\s*$")
_QUICK_RE = re.compile(r"^\s*(?:▶\s*)?(?:퀵\s*매뉴얼|Quick\s*Manual)\s*$", re.IGNORECASE)

# Sections whose content is safety instruction rather than description. Chunks
# from these are flagged so retrieval and prompting can treat them as
# non-negotiable rather than as background prose.
SAFETY_SECTIONS = {1, 3}

_SAFETY_TERMS = (
    "금지", "위험", "화상", "절대", "주의", "경고", "안전", "하지 마", "안 됩니다",
    "사용금지", "폭발", "가연성", "휘발성", "유독", "부식", "감전", "누전",
)


def strip_page_markers(text: str) -> str:
    """Remove the "- 7 -" footer line that appears on every page."""
    return _PAGE_MARKER_RE.sub("", text)


def normalize_heading(title: str) -> str:
    """Collapse the manual's decorative letter spacing: "안 전 수 칙" -> "안전수칙".

    Headings are typeset with spaces between every syllable, so the raw string
    never matches the table of contents or a user's phrasing.
    """
    compact = re.sub(r"\s+", " ", title).strip()
    # Only collapse when the spacing is decorative, i.e. nearly every token is
    # a single syllable. "규격 및 제원" must keep its real word boundaries.
    tokens = compact.split(" ")
    if len(tokens) > 1 and all(len(t) == 1 for t in tokens):
        return "".join(tokens)
    return compact


def find_headings(page_text: str) -> list[tuple[int, str]]:
    """Return [(section_number, title), ...] for headings starting on a page."""
    found = []
    for line in page_text.splitlines():
        match = _HEADING_RE.match(line)
        if match:
            number = int(match.group(1))
            if 1 <= number <= 13:
                found.append((number, normalize_heading(match.group(2))))
        elif _QUICK_RE.match(line):
            found.append((14, "퀵 매뉴얼"))
    return found


def is_heading_line(line: str) -> bool:
    """True when a single line opens a numbered section or the quick manual."""
    return bool(_HEADING_RE.match(line) and 1 <= int(_HEADING_RE.match(line).group(1)) <= 13) \
        or bool(_QUICK_RE.match(line))


def find_subsection(line: str) -> str | None:
    """Return "2) 사용방법" when a line opens a subsection, else None."""
    match = _SUBSECTION_RE.match(line)
    if not match:
        return None
    title = normalize_heading(match.group(2))
    # A numbered list item ("1) 전원플러그를 연결하십시오.") is not a heading;
    # headings are short noun phrases and do not end in a verb ending.
    if title.endswith(("니다.", "시오.", "습니다", "하십시오")):
        return None
    return f"{match.group(1)}) {title}"


def is_safety_critical(section_number: int | None, text: str) -> bool:
    if section_number in SAFETY_SECTIONS:
        return True
    return any(term in text for term in _SAFETY_TERMS)


def breadcrumb(
    section_number: int | None, section_title: str | None, page: int,
    subsection: str | None = None,
) -> str:
    """Context line prepended to every chunk.

    Retrieval returns fragments stripped of their surroundings, so each chunk
    has to restate where it sits in the document. Without this, a table row is
    just numbers and the model has no basis to cite a page.
    """
    parts = [DOC_TITLE]
    if section_number and section_title:
        label = "퀵 매뉴얼" if section_number == 14 else f"{section_number}. {section_title}"
        parts.append(label)
    if subsection:
        parts.append(subsection)
    parts.append(f"p.{page}")
    return "[" + " | ".join(parts) + "]"
