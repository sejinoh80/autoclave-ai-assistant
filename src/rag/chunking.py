"""Structure-aware chunking for the SKS-500V manual.

The previous implementation cut the manual every 500 characters with no regard
for what it was cutting. On a medical device manual that produced two specific,
demonstrated failures:

  * Tables were sliced between their header row and their values, so a chunk
    could say "고무장갑 ... 20 ... -" with no column labels. Nothing in the
    chunk indicates whether 20 refers to 121°C or 132°C.
  * Safety rules were cut mid-sentence. One chunk ended on
    "...액체는 절대 사용하지", dropping the negation "않습니다" into the next
    chunk and inverting the meaning of a prohibition.

This module instead treats the manual as what it is: numbered sections
containing bullet-structured instructions and tables. Its invariants are

  1. A table is never split between its header and its values -- every emitted
     fragment carries the header.
  2. A bullet or numbered instruction is never split mid-item, so a rule and
     its negation always stay together.
  3. Every chunk begins with a breadcrumb naming the document, section and
     page, so a retrieved fragment can always be located and cited.
"""

from __future__ import annotations

import json
import re

import pymupdf

from rag import structure
from rag.config import FIGURES_PATH, MAX_CHUNK_CHARS, TARGET_CHUNK_CHARS
from rag.structure import ROW_LEVEL_TABLES, TABLE_HEADER_ROWS, TRANSPOSED_TABLES
from rag.tables import extract_tables

# Bullet markers used by the manual. Top-level markers open a new instruction;
# sub markers belong to the instruction above them and must never be separated
# from it -- the liquid-sterilization rules on p3 are three sub-items under one
# top-level bullet, and each is meaningless alone.
_TOP_MARKER_RE = re.compile(r"^\s{0,6}([•▶]|\d{1,2}\)|※)\s*")
_SUB_MARKER_RE = re.compile(r"^\s*([①-⑳]|[▪◦▫]|-\s)\s*")


def _page_tables(page, page_number: int):
    overrides = {
        index: rows
        for (pno, index), rows in TABLE_HEADER_ROWS.items()
        if pno == page_number
    }
    transposed = {index for (pno, index) in TRANSPOSED_TABLES if pno == page_number}
    return extract_tables(page, overrides, transposed)


def _narrative_text(page, tables) -> str:
    """Page text with table regions removed.

    Table content is emitted separately with its structure intact, so leaving
    the flattened copy in the narrative would both duplicate it and reintroduce
    the header-less cell soup this module exists to avoid.
    """
    boxes = [pymupdf.Rect(t.bbox) for t in tables]
    kept = []
    for block in page.get_text("blocks"):
        x0, y0, x1, y1, text = block[0], block[1], block[2], block[3], block[4]
        if not text.strip():
            continue
        rect = pymupdf.Rect(x0, y0, x1, y1)
        area = rect.get_area()
        # A block belongs to a table when most of it lies inside the table's
        # rectangle; a small overlap is just a caption brushing the border.
        if any((rect & box).get_area() > 0.5 * area for box in boxes if area > 0):
            continue
        kept.append(text)
    return structure.strip_page_markers("\n".join(kept))


def _parse_atoms(text: str) -> list[str]:
    """Group narrative lines into atomic instructions.

    An atom is one complete instruction: a top-level bullet together with every
    sub-item and wrapped continuation line beneath it. Atoms are the smallest
    unit this module will ever place in a chunk, which is what guarantees a
    prohibition never loses its negation.
    """
    atoms: list[list[str]] = []
    for raw_line in text.splitlines():
        line = raw_line.rstrip()
        if not line.strip():
            continue
        if structure.is_heading_line(line) or _TOP_MARKER_RE.match(line) or not atoms:
            atoms.append([line])
        else:
            # Sub-items and wrapped lines both attach to the open atom.
            atoms[-1].append(line)
    return ["\n".join(a).strip() for a in atoms if "\n".join(a).strip()]


def _split_oversized_atom(atom: str) -> list[str]:
    """Break an unusually long instruction at sub-item boundaries only.

    Section 8's operating procedure has one bullet enumerating all seven cycle
    phases. It exceeds the chunk budget, but splitting it at a sub-item edge
    keeps every individual phase description intact, and the lead line is
    repeated so each part keeps its subject.
    """
    if len(atom) <= MAX_CHUNK_CHARS:
        return [atom]

    lines = atom.splitlines()
    lead = lines[0]
    parts, current = [], [lead]
    for line in lines[1:]:
        prospective = len("\n".join(current + [line]))
        if prospective > MAX_CHUNK_CHARS and len(current) > 1 and _SUB_MARKER_RE.match(line):
            parts.append("\n".join(current))
            current = [lead, line]
        else:
            current.append(line)
    parts.append("\n".join(current))
    return parts


def _pack(atoms: list[str]) -> list[str]:
    """Pack whole atoms into chunks up to the target size.

    Packing is by atom, never by character, so a chunk boundary can only ever
    fall between two complete instructions.
    """
    chunks: list[str] = []
    current: list[str] = []
    for atom in atoms:
        # A section or subsection heading always opens a new chunk. Two of them
        # can start on the same page (p6 carries both 사용목적 and 외관 및 명칭;
        # p12 carries 보관방법, 관리방법 and 자가점검), and packing them together
        # would file one under the other's title.
        first_line = atom.splitlines()[0]
        starts_section = bool(
            structure.is_heading_line(first_line) or structure.find_subsection(first_line)
        )
        for piece in _split_oversized_atom(atom):
            candidate = current + [piece]
            if current and (starts_section or len("\n".join(candidate)) > TARGET_CHUNK_CHARS):
                chunks.append("\n".join(current))
                current = [piece]
            else:
                current = candidate
            starts_section = False
    if current:
        chunks.append("\n".join(current))
    return chunks


def _record(
    body: str, page: int, section, content_type: str,
    label: str = "", subsection: str | None = None,
) -> dict:
    number, title = section
    header = structure.breadcrumb(number, title, page, subsection)
    if label:
        header = f"{header} {label}"
    safety = structure.is_safety_critical(number, body)
    if content_type == "text" and safety:
        # Prohibitions and cautions are retrieved and presented differently
        # from descriptive prose, so they carry their own structural type
        # rather than being distinguishable only by a flag.
        content_type = "warning"
    return {
        "page": page,
        "section_no": number,
        "section_title": title,
        "subsection": subsection,
        "content_type": content_type,
        "breadcrumb": header,
        "body": body,
        "text": f"{header}\n{body}",
        "safety_critical": safety,
    }


def _table_chunks(
    table, page: int, section, page_number: int, index: int, subsection: str | None = None,
) -> list[dict]:
    """Emit a table as a whole plus, when useful, one chunk per row.

    Both granularities are kept on purpose. The whole-table chunk answers
    comparative questions ("어느 코스가 가장 오래 걸리나"); the per-row chunks
    give a single error code or a single spec line its own embedding so it can
    be retrieved precisely. Every row chunk repeats the header.
    """
    caption = f"(표: {len(table.rows)}행)"
    records = [_record(table.markdown, page, section, "table", caption, subsection)]

    if (page_number, index) not in ROW_LEVEL_TABLES:
        return records

    for row in table.rows:
        key = next((c for c in row if c), "")
        body = table.row_markdown(row)
        sentences = table.row_as_sentences(row)
        # The sentence form embeds far better than pipe-delimited cells, while
        # the Markdown form keeps the exact column alignment -- so both are
        # kept. For key-value rows the two renderings coincide, and repeating
        # the line would only dilute the embedding.
        if sentences and sentences.replace(" ", "") not in body.replace(" ", ""):
            body = f"{body}\n\n{sentences}"
        records.append(_record(body, page, section, "table_row", f"(표 항목: {key})", subsection))
    return records


def _figure_chunks() -> list[dict]:
    """Chunks for content that exists only as an image in the PDF.

    The wiring diagram on p14 extracts as 17 characters; the cycle-selection
    buttons referenced throughout the operating procedure are inline icons, so
    the instructions read "[ ] 버튼을 3초간 길게 누르면" with the subject missing.
    None of it is reachable by text extraction at any chunk size.

    These transcriptions are read off the rendered pages and stored in
    data/figures.json. They are the one part of the index that is not derived
    from the PDF's own text, so each chunk is labelled 도면 판독 to keep that
    provenance visible to the reader and to the model.
    """
    if not FIGURES_PATH.exists():
        return []
    with open(FIGURES_PATH, encoding="utf-8") as handle:
        payload = json.load(handle)

    records = []
    for figure in payload.get("figures", []):
        records.append(_record(
            figure["text"],
            figure["page"],
            (figure["section_no"], figure["section_title"]),
            "figure",
            f"(도면: {figure['title']})",
        ))
    return records


def chunk_pdf(pdf_path) -> list[dict]:
    """Extract the manual into structure-aware chunks."""
    chunks: list[dict] = []
    section: tuple[int | None, str | None] = (None, None)
    subsection: str | None = None

    with pymupdf.open(pdf_path) as doc:
        for page_number, page in enumerate(doc, start=1):
            tables = _page_tables(page, page_number)
            narrative = _narrative_text(page, tables)

            if page_number == structure.TOC_PAGE:
                # The table of contents lists every section heading, so letting
                # it drive section state would mislabel the page and the entry
                # itself is navigation, not content.
                chunks.append(_record(narrative.strip(), page_number, (None, None), "toc"))
                continue

            headings = structure.find_headings(narrative)
            if headings:
                section = headings[0]

            for atom_chunk in _pack(_parse_atoms(narrative)):
                # A heading appearing mid-page opens the section that the text
                # after it belongs to (p6 carries both 사용목적 and 외관 및 명칭).
                local = structure.find_headings(atom_chunk)
                if local:
                    section = local[-1]
                    subsection = None
                for line in atom_chunk.splitlines():
                    found = structure.find_subsection(line)
                    if found:
                        subsection = found
                        break
                chunks.append(_record(atom_chunk, page_number, section, "text", subsection=subsection))

            for index, table in enumerate(tables):
                chunks.extend(
                    _table_chunks(table, page_number, section, page_number, index, subsection)
                )

    chunks.extend(_figure_chunks())
    return chunks
