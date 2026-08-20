"""Reconstruct PDF tables as Markdown, preserving row/column structure.

`page.get_text()` flattens a table into a stream of newline-separated cells,
which destroys the only thing that makes a table meaningful: which value sits
under which header. That flattening is what let the baseline pipeline answer
"기구2 코스의 멸균온도" with 132℃ instead of 121℃ -- the header row and the
value row both survived, but their alignment did not.

PyMuPDF's `find_tables()` recovers the true cell grid for every table in this
manual, including cell rectangles. We use those rectangles to resolve merged
cells correctly, then keep the header attached to every fragment we emit.
"""

from __future__ import annotations

import re

_WS_RE = re.compile(r"\s+")
_HANGUL_SYLLABLE_RE = re.compile(r"^[가-힣]$")
_TRAILING_PAREN_RE = re.compile(r"\s*(\([^)]*\))\s*$")


def _despace(text: str) -> str:
    """Undo the manual's decorative letter spacing ("고  장  원  인" -> "고장원인").

    Applied only when *every* token in the cell is a lone Hangul syllable,
    optionally followed by a parenthetical ("건 조 시 간 (분)"). That test is
    what keeps ordinary prose intact: "무명천이나 종이로 싼 것" ends in two
    one-syllable words, and joining those into "싼것" would corrupt real
    content while fixing nothing.
    """
    head, suffix = text, ""
    match = _TRAILING_PAREN_RE.search(text)
    if match:
        head, suffix = text[: match.start()], " " + match.group(1)

    tokens = [t for t in head.split(" ") if t]
    if len(tokens) >= 2 and all(_HANGUL_SYLLABLE_RE.match(t) for t in tokens):
        return "".join(tokens) + suffix
    # Not decorative spacing -- leave the cell exactly as the PDF had it.
    return text


def _clean(cell: str | None) -> str:
    """Collapse intra-cell whitespace: PDF cell text carries hard wraps and
    the manual's decorative letter spacing ("고  장  원  인")."""
    if not cell:
        return ""
    return _despace(_WS_RE.sub(" ", cell).strip())


def _row_bounds(rows) -> list[tuple[float, float]]:
    bounds = []
    for row in rows:
        ys = [(c[1], c[3]) for c in row.cells if c]
        bounds.append((min(y for y, _ in ys), max(y for _, y in ys)) if ys else (0.0, 0.0))
    return bounds


def _resolve_merges(grid: list[list[str]], rows, header_rows: int) -> list[list[str]]:
    """Fill in cells that `find_tables()` reports as None.

    A None cell means "some neighbouring cell's rectangle covers this slot",
    but the direction matters and the two cases need opposite treatment:

      * Vertical merge -- a category cell above spans down into this row
        (기 구 covering five rows on p13, 챔 버 covering four on p7). The label
        must be repeated, otherwise a per-row chunk loses the category that
        makes it interpretable.

      * Horizontal merge -- a cell to the left spans across this column (every
        spec row on p7, where the label box covers columns 0-1). Repeating the
        value here would invent a column that does not exist.

    We tell them apart geometrically: look up the column for the nearest real
    cell; if its rectangle extends below this row's top edge, it is a genuine
    vertical span. Header rows additionally get filled rightwards so a spanning
    header label ("최소멸균시간(분)") labels each column it actually covers.
    """
    ncols = max((len(r.cells) for r in rows), default=0)
    bounds = _row_bounds(rows)
    out = [list(r) + [""] * (ncols - len(r)) for r in grid]

    for ri, row in enumerate(rows):
        for ci in range(ncols):
            cell = row.cells[ci] if ci < len(row.cells) else None
            if cell is not None:
                continue
            for rj in range(ri - 1, -1, -1):
                above = rows[rj].cells[ci] if ci < len(rows[rj].cells) else None
                if above is None:
                    continue
                # Tolerance guards against hairline rounding on cell borders.
                if above[3] > bounds[ri][0] + 1.0:
                    out[ri][ci] = out[rj][ci]
                break

    for ri in range(min(header_rows, len(out))):
        last = ""
        for ci in range(ncols):
            if out[ri][ci]:
                last = out[ri][ci]
            elif last:
                out[ri][ci] = last
    return out


def _merge_header_rows(rows: list[list[str]], header_rows: int) -> list[str]:
    """Flatten a multi-row header into one label per column.

    The 멸균/건조시간 table (p13) has a two-level header: "최소멸균시간(분)"
    spans two columns distinguished only on the second row by "121°C (250°F)"
    and "132°C (270°F)". Joining the levels yields the label a reader needs.
    """
    width = max((len(r) for r in rows[:header_rows]), default=0)
    header = []
    for ci in range(width):
        parts = []
        for row in rows[:header_rows]:
            value = row[ci] if ci < len(row) else ""
            if value and value not in parts:
                parts.append(value)
        header.append(" ".join(parts))
    return header


def _render(header: list[str], rows: list[list[str]]) -> str:
    width = max(len(header), max((len(r) for r in rows), default=0))

    def line(cells):
        return "| " + " | ".join((cells[i] if i < len(cells) else "") for i in range(width)) + " |"

    return "\n".join([line(header), "|" + "|".join([" --- "] * width) + "|", *(line(r) for r in rows)])


class ReconstructedTable:
    """A PDF table recovered as an optional header plus data rows.

    `header` is empty for key-value spec tables (p7 규격 및 제원, p15 품질보증서),
    which have no header row at all -- their first column *is* the label.
    """

    def __init__(self, header: list[str], rows: list[list[str]], bbox, caption: str = ""):
        self.header = header
        self.rows = rows
        self.bbox = bbox
        self.caption = caption

    @property
    def has_header(self) -> bool:
        return bool(self.header)

    @property
    def markdown(self) -> str:
        if not self.has_header:
            return "\n".join(self._kv_line(r) for r in self.rows)
        return _render(self.header, self.rows)

    @staticmethod
    def _kv_line(row: list[str]) -> str:
        cells = [c for c in row if c]
        # Vertical fill can repeat a spanning label into consecutive columns;
        # collapse the repeat so the line reads "챔 버 / 용량 / 50 Liter".
        deduped = [c for i, c in enumerate(cells) if i == 0 or c != cells[i - 1]]
        return "- " + " / ".join(deduped)

    def row_markdown(self, row: list[str]) -> str:
        """One data row rendered with its full header kept above it.

        This is the core accuracy guarantee: any table fragment that can be
        retrieved on its own still carries the column labels needed to read
        its numbers correctly.
        """
        if not self.has_header:
            return self._kv_line(row)
        return _render(self.header, [row])

    def row_as_sentences(self, row: list[str]) -> str:
        """Header/value pairs spelled out ("최소멸균시간(분) 121°C (250°F): 20").

        Markdown pipes survive retrieval but embed poorly; an explicit
        label-value restatement gives the vector side text shaped more like
        the user's actual question.
        """
        if not self.has_header:
            return self._kv_line(row).lstrip("- ")
        parts = []
        seen_labels: set[str] = set()
        for i, cell in enumerate(row):
            label = self.header[i] if i < len(self.header) else ""
            if not cell:
                continue
            # A horizontally merged header labels several columns; repeating it
            # verbatim reads as a duplicated field.
            if label in seen_labels:
                label = ""
            elif label:
                seen_labels.add(label)
            # An intentionally blank cell means the manual specifies no value
            # for that condition. Saying so explicitly is the difference
            # between a correct refusal and an invented number.
            value = "해당 없음(설명서에 규정되지 않음)" if cell.strip() == "-" else cell
            if label and value != label:
                parts.append(f"{label}: {value}")
            else:
                parts.append(value)
        return " / ".join(parts)


def _transpose(grid: list[list[str]]) -> list[list[str]]:
    width = max((len(r) for r in grid), default=0)
    return [[(row[c] if c < len(row) else "") for row in grid] for c in range(width)]


def extract_tables(
    page,
    header_rows_by_index: dict[int, int] | None = None,
    transpose_indices: set[int] | None = None,
) -> list[ReconstructedTable]:
    """Recover every table on a page.

    `header_rows_by_index` declares how many leading rows form the header for
    each table on the page, keyed by table index; 0 marks a key-value table
    with no header. These counts are declared per table in `structure.py` and
    verified against the PDF rather than guessed, because misreading a header
    row silently shifts every value by one column -- exactly the failure mode
    this module exists to prevent.
    """
    overrides = header_rows_by_index or {}
    transposed = transpose_indices or set()
    results = []
    for ti, table in enumerate(page.find_tables().tables):
        raw = [[_clean(c) for c in row] for row in table.extract()]
        if len(raw) < 2:
            continue
        header_rows = overrides.get(ti, 1)
        resolved = _resolve_merges(raw, table.rows, header_rows)
        if ti in transposed:
            # Merges are resolved against the original geometry first, then the
            # grid is flipped so each entity occupies a row.
            resolved = _transpose(resolved)
            header_rows = 1

        header = _merge_header_rows(resolved, header_rows) if header_rows else []
        body = [r for r in resolved[header_rows:] if any(r)]
        if not body:
            continue
        results.append(ReconstructedTable(header, body, table.bbox))
    return results
