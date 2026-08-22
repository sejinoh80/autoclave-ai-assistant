"""Packing retrieved chunks into the prompt without repeating table scaffolding.

Invariant 1 (rag.tables) requires that every retrieved table fragment carries
its own column headers, so `table_row` chunks each embed the breadcrumb, the
header row and the separator. That is correct in the index and wasteful in the
prompt: retrieval for a table question almost always returns several rows of the
*same* table, and each one re-sends the same header block.

Measured on data/manual.db: 44% of all `table_row` characters are breadcrumb and
header lines, and there are only six distinct tables across 68 row chunks, so
sibling rows are the normal retrieval result, not an edge case. On the Raspberry
Pi target prompt processing is a large share of query latency, and those bytes
are paid on every single query -- they are outside the system prompt, so
llama-server's prefix reuse never covers them.

This module re-joins sibling rows into one block that keeps a single copy of the
scaffolding:

    [breadcrumb] (표 항목: A)        [breadcrumb] (표 항목: A, B)
    | 구분 | 멸균온도 |               | 구분 | 멸균온도 |
    | --- | --- |             ->     | --- | --- |
    | A | 121℃ |                     | A | 121℃ |
                                     | B | 132℃ |
    [breadcrumb] (표 항목: B)
    | 구분 | 멸균온도 |               구분: A / 멸균온도: 121℃
    | --- | --- |                    구분: B / 멸균온도: 132℃
    | B | 132℃ |

Every header stays attached to its values and no cell text is rewritten, so
invariant 1 holds -- more strongly than before, since the model now sees one
real table instead of several one-row tables that it has to recognize as
siblings.

It is nonetheless a change to what the model reads, and this pipeline treats
that as unproven until rag.sweep says otherwise: MERGE_SIBLING_TABLE_ROWS is off
by default. See README, "지연시간".

Anything that does not parse as exactly this shape is passed through unchanged,
in its original position.
"""

from __future__ import annotations

from rag.config import MERGE_SIBLING_TABLE_ROWS

_ITEM_MARKER = " (표 항목: "


class _Row:
    """One parsed row chunk. Attributes are raw substrings of the chunk text --
    nothing is normalized, so re-joining them is lossless.

    Two shapes occur in manual.db. A *table* row carries a markdown header,
    separator and value line (p.9, p.11, p.13 ...). A *list* row is a key/value
    line with no header at all (p.7 규격 및 제원: `- 제품명 / 고압증기멸균기`),
    where the only repeated text is the breadcrumb.
    """

    __slots__ = ("kind", "breadcrumb", "item", "header", "separator", "values", "flat")

    def __init__(self, kind, breadcrumb, item, header, separator, values, flat):
        self.kind = kind
        self.breadcrumb = breadcrumb
        self.item = item
        self.header = header
        self.separator = separator
        self.values = values
        self.flat = flat

    @property
    def key(self) -> tuple[str, str, str, str]:
        # Same table = same breadcrumb *and* same header. Breadcrumb alone is
        # not enough: one page can hold two tables with different columns, and
        # merging across them would put values under the wrong headers.
        return (self.kind, self.breadcrumb, self.header, self.separator)


def _parse_row(text: str) -> _Row | None:
    lines = text.split("\n")
    if len(lines) < 2 or not lines[0].startswith("["):
        return None
    head, marker, item = lines[0].partition(_ITEM_MARKER)
    if not marker or not item.endswith(")"):
        return None
    item = item[:-1]
    body = lines[1:]

    if not any(line.startswith("|") for line in body):
        # List row: every line stands on its own (it names its own field), so
        # there is nothing to keep aligned and nothing to lose by concatenating.
        if not all(line.startswith("- ") or not line.strip() for line in body):
            return None
        return _Row("list", head, item, "", "", "", "\n".join(body).strip())

    pipe_indices = [i for i, line in enumerate(lines) if line.startswith("|")]
    # header, separator, and exactly one value row -- that is what the chunker
    # emits. More or fewer means this is a whole-table chunk or something else.
    if pipe_indices != [1, 2, 3]:
        return None
    header, separator, values = lines[1], lines[2], lines[3]
    if set(separator.replace("|", "").replace("-", "").strip()):
        return None

    return _Row("table", head, item, header, separator, values, "\n".join(lines[4:]).strip())


def _render(rows: list[_Row]) -> str:
    first = rows[0]
    items = ", ".join(dict.fromkeys(r.item for r in rows))
    block = [f"{first.breadcrumb}{_ITEM_MARKER}{items})"]
    if first.kind == "table":
        block += [first.header, first.separator, *(r.values for r in rows)]
    flats = [r.flat for r in rows if r.flat]
    if flats:
        if first.kind == "table":
            block.append("")
        block.extend(flats)
    return "\n".join(block)


def pack_contexts(texts: list[str], merge: bool | None = None) -> list[str]:
    """Merge sibling table rows; leave everything else exactly as it was.

    Ordering follows first appearance, so the highest-ranked chunk stays first
    and a merged group sits where its best-ranked member was.
    """
    if merge is None:
        merge = MERGE_SIBLING_TABLE_ROWS
    if not merge or len(texts) < 2:
        return list(texts)

    slots: list[str | tuple[str, str, str, str]] = []
    groups: dict[tuple[str, str, str, str], list[_Row]] = {}
    for text in texts:
        row = _parse_row(text)
        if row is None:
            slots.append(text)
            continue
        if row.key not in groups:
            groups[row.key] = []
            slots.append(row.key)
        groups[row.key].append(row)

    return [slot if isinstance(slot, str) else _render(groups[slot]) for slot in slots]
