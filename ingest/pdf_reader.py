"""Read a PDF into a flat list of text lines, with the layout facts the chunker needs.

What this module handles:
  * Font size: the most common size is the body text. Much smaller text is footnotes
    (and the superscript numbers that point at them); larger text is headings.
  * Bold: notice and FAQ headings are bold.
  * Running headers/footers: any line that repeats on most pages is dropped.
  * Tables of contents: lines with dot leaders ("Preface ...... 5") are dropped.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import pdfplumber

# Text this many points smaller than the body is treated as footnote text.
FOOTNOTE_SIZE_GAP = 1.5
TOC_LINE = re.compile(r"\.{6,}\s*\d+\s*$")
FOOTNOTE_START = re.compile(r"^(\d{1,3})\s*(\S.*)$")


@dataclass
class Line:
    text: str
    page: int
    size: float = 11.0
    bold: bool = False
    top: float = 0.0
    footnote_refs: list[str] = field(default_factory=list)


@dataclass
class PdfContent:
    lines: list[Line]
    footnotes: dict[str, str]
    body_size: float
    page_count: int
    warnings: list[str]


def _is_bold(chars: list[dict]) -> bool:
    visible = [c for c in chars if c["text"].strip()]
    if not visible:
        return False
    bold = sum("bold" in c["fontname"].lower() for c in visible)
    return bold / len(visible) > 0.6


def _line_size(chars: list[dict]) -> float:
    sizes = Counter(round(c["size"], 1) for c in chars if c["text"].strip())
    return sizes.most_common(1)[0][0] if sizes else 0.0


def _clean(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def read_pdf(path: Path) -> PdfContent:
    warnings: list[str] = []
    lines: list[Line] = []
    footnotes: dict[str, str] = {}
    markers: list[tuple[int, float, str]] = []  # (page, top, footnote number)

    with pdfplumber.open(path) as pdf:
        sizes = Counter(round(c["size"], 1) for p in pdf.pages for c in p.chars if c["text"].strip())
        if not sizes:
            return PdfContent([], {}, 0.0, len(pdf.pages), ["no extractable text (scanned PDF?)"])
        body_size = sizes.most_common(1)[0][0]
        small = body_size - FOOTNOTE_SIZE_GAP

        last_footnote = None
        for page_no, page in enumerate(pdf.pages, start=1):
            if not page.chars:
                warnings.append(f"page {page_no} has no extractable text")
                continue

            body = page.filter(lambda o: o.get("object_type") != "char" or o["size"] > small)
            page_lines = []
            for raw in body.extract_text_lines():
                text = _clean(raw["text"])
                if text:
                    page_lines.append(Line(text, page_no, _line_size(raw["chars"]), _is_bold(raw["chars"]), raw["top"]))
            lines.extend(page_lines)

            # Small text is one of three things:
            #   a superscript reference inside a body line   "...Information Security¹"
            #   a footnote label on its own line              "¹" followed by the note below it
            #   footnote text                                  "2 The roles and responsibilities..."
            tiny = page.filter(lambda o: o.get("object_type") == "char" and o["size"] <= small)
            for raw in tiny.extract_text_lines():
                text = _clean(raw["text"])
                if re.fullmatch(r"\d{1,3}( \d{1,3})*", text):
                    beside_body = any(abs(ln.top - raw["top"]) < 8 for ln in page_lines)
                    if beside_body:
                        markers.extend((page_no, raw["top"], n) for n in text.split())
                    else:
                        last_footnote = text
                        footnotes[last_footnote] = ""
                elif m := FOOTNOTE_START.match(text):
                    last_footnote = m.group(1)
                    footnotes[last_footnote] = m.group(2)
                elif last_footnote:  # continuation line of the previous footnote
                    footnotes[last_footnote] = (footnotes[last_footnote] + " " + text).strip()
                else:
                    warnings.append(f"page {page_no}: small text not linked to a footnote: {text[:40]!r}")

    lines = _drop_repeated_lines(lines, page_count=len(pdf.pages))
    lines = [ln for ln in lines if not TOC_LINE.search(ln.text)]
    _attach_markers(lines, markers, warnings)

    if any("(cid:" in ln.text for ln in lines):
        warnings.append("unmapped glyphs '(cid:..)' in text: some characters were not decoded")
    return PdfContent(lines, footnotes, body_size, len(pdf.pages), warnings)


def _drop_repeated_lines(lines: list[Line], page_count: int) -> list[Line]:
    """Remove running headers/footers: lines (ignoring digits) seen on at least half the pages."""
    if page_count < 3:
        return lines

    def key(ln: Line) -> str:
        return re.sub(r"\d+", "#", ln.text)

    pages_per_key: dict[str, set[int]] = {}
    for ln in lines:
        pages_per_key.setdefault(key(ln), set()).add(ln.page)
    repeated = {k for k, pages in pages_per_key.items() if len(pages) >= max(3, page_count / 2)}
    return [ln for ln in lines if key(ln) not in repeated]


def _attach_markers(lines: list[Line], markers: list[tuple[int, float, str]], warnings: list[str]) -> None:
    """Link each superscript footnote number to the body line it sits on."""
    for page, top, number in markers:
        candidates = [ln for ln in lines if ln.page == page and abs(ln.top - top) < 8]
        if candidates:
            nearest = min(candidates, key=lambda ln: abs(ln.top - top))
            nearest.footnote_refs.append(number)
        else:
            warnings.append(f"footnote marker {number} on page {page} not matched to a line")
