"""PDF text extraction."""

import fitz  # pymupdf


def load_pdf_pages(pdf_path) -> list[tuple[int, str]]:
    """Return [(page_number, page_text), ...], 1-indexed pages."""
    pages = []
    with fitz.open(pdf_path) as doc:
        for i, page in enumerate(doc, start=1):
            text = page.get_text().strip()
            if text:
                pages.append((i, text))
    return pages
