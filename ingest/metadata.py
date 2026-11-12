"""Work out what kind of document a PDF is and read its header metadata.

Every value comes from the document text itself. When a field cannot be found it
is left as None and a warning is raised, rather than guessed.

Three document types are supported:
  notice      "MAS Notice No.: FSM-N05" header, plus cancellation notices
  guidelines  cover page with a title and a "Month YYYY" date
  faq         first line starts with "Frequently Asked Questions"
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime

from ingest.pdf_reader import Line

MONTHS = "January|February|March|April|May|June|July|August|September|October|November|December"
FULL_DATE = re.compile(rf"\b(\d{{1,2}} (?:{MONTHS}) \d{{4}})\b")
MONTH_YEAR = re.compile(rf"^((?:{MONTHS}) \d{{4}})$")
LAST_REVISED = re.compile(rf"Last revised on (\d{{1,2}} (?:{MONTHS}) \d{{4}})")
NOTICE_NO = re.compile(r"MAS Notice No\.?:\s*(\S+)")
SMALL_WORDS = {"on", "of", "and", "to", "the", "in", "for", "under", "or"}
ACRONYMS = {"MAS", "IT"}


@dataclass
class DocMeta:
    doc_type: str  # "notice" | "guidelines" | "faq" | "unknown"
    title: str | None = None
    notice_number: str | None = None
    applies_to: str | None = None
    issue_date: str | None = None  # ISO: YYYY-MM-DD, or YYYY-MM when only month is given
    last_revised: str | None = None
    body_start: int = 0  # index of the first line after the header block
    warnings: list[str] = field(default_factory=list)


def to_iso(date_text: str) -> str:
    """'9 May 2024' -> '2024-05-09'; 'January 2021' -> '2021-01'."""
    for fmt, out in (("%d %B %Y", "%Y-%m-%d"), ("%B %Y", "%Y-%m")):
        try:
            return datetime.strptime(date_text, fmt).strftime(out)
        except ValueError:
            continue
    raise ValueError(f"unrecognised date: {date_text!r}")


def title_case(text: str) -> str:
    """'NOTICE ON CYBER HYGIENE' -> 'Notice on Cyber Hygiene' (keeps acronyms like 'MAS')."""
    words = []
    for i, word in enumerate(text.split()):
        lower = word.lower()
        if word in ACRONYMS:
            words.append(word)
        elif i > 0 and lower in SMALL_WORDS:
            words.append(lower)
        else:
            words.append(word.capitalize())
    return " ".join(words)


def _is_all_caps(text: str) -> bool:
    letters = [c for c in text if c.isalpha()]
    return len(letters) >= 4 and all(c.isupper() for c in letters)


def extract_metadata(lines: list[Line]) -> DocMeta:
    if not lines:
        return DocMeta("unknown", warnings=["document has no text"])

    first_page = [ln.text for ln in lines if ln.page == 1]
    if first_page[0].startswith("Frequently Asked Questions"):
        meta = _faq_meta(first_page)
    elif any("MAS Notice" in t for t in first_page[:3]):
        meta = _notice_meta(first_page)
    elif any(t.strip() == "Guidelines" or t.endswith(" Guidelines") for t in first_page):
        meta = _guidelines_meta(first_page)
    else:
        return DocMeta("unknown", warnings=["unrecognised layout: not a notice, guideline or FAQ"])

    for name in ("title", "issue_date"):
        if getattr(meta, name) is None:
            meta.warnings.append(f"no {name.replace('_', ' ')} found in document text")
    if meta.doc_type == "notice" and meta.notice_number is None:
        meta.warnings.append("no notice number found in document text")
    return meta


def _notice_meta(first_page: list[str]) -> DocMeta:
    """Header layout, top to bottom:
        MAS Notice No.: FSM-N05          (cancellations: "MAS Notices 911 and FSM-N15 (Cancellation) 2026")
        Notice to banks in Singapore     (may wrap onto two lines)
        Financial Services and Markets Act 2022
        Issue Date: 09 May 2024 [Last revised on 20 August 2024]
        NOTICE ON TECHNOLOGY RISK MANAGEMENT   (all caps; the body starts after it)
    """
    meta = DocMeta("notice")
    if first_page[0].startswith("MAS Notices"):
        meta.notice_number = first_page[0]

    applies: list[str] = []
    title_lines: list[str] = []
    in_applies = False
    for i, text in enumerate(first_page):
        if title_lines and not _is_all_caps(text):
            meta.body_start = i  # the all-caps title block has ended
            break
        if m := NOTICE_NO.search(text):
            meta.notice_number = m.group(1)
        if text.startswith("Notice to"):
            in_applies = True
        if text.startswith("Financial Services and Markets Act"):
            in_applies = False
        if in_applies:
            applies.append(text)
        if meta.issue_date is None and (m := FULL_DATE.search(text)):
            meta.issue_date = to_iso(m.group(1))
        if m := LAST_REVISED.search(text):
            meta.last_revised = to_iso(m.group(1))
        if _is_all_caps(text):
            title_lines.append(text)

    meta.title = title_case(" ".join(title_lines)) if title_lines else None
    meta.applies_to = " ".join(applies) or None
    return meta


def _guidelines_meta(first_page: list[str]) -> DocMeta:
    meta = DocMeta("guidelines")
    title = []
    for text in first_page:
        if m := MONTH_YEAR.match(text):
            meta.issue_date = to_iso(m.group(1))
        else:
            title.append(text)
    meta.title = " ".join(title) or None
    meta.body_start = len(first_page)  # page 1 is the cover
    return meta


def _faq_meta(first_page: list[str]) -> DocMeta:
    meta = DocMeta("faq", title=first_page[0], body_start=1)
    # FAQ PDFs carry no issue date in their text; leave it empty rather than guess.
    return meta
