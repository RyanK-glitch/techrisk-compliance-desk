"""Split a document's lines into chunks, one numbered clause per chunk.

Clauses are the natural unit of a regulation: "4.1", "7" or "Q10.2" is what people
cite. The rules:

  1. A heading (e.g. "IV. Cyber Hygiene Practices", "8.2 System Recoverability")
     starts a new section. Every chunk records the section it falls under.
  2. A line starting with a clause number starts a new clause, but only if that
     number is a plausible next number. This stops a wrapped line such as
     "12 months, ..." from being mistaken for clause 12.
  3. Anything else continues the current clause.
  4. A clause longer than max_chars is split, but only at the end of a sentence or
     list item, so no clause is cut mid-sentence.

This module is pure logic on Line objects: it never opens a PDF, so it is easy to test.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from ingest.pdf_reader import Line

# "4", "4.1", "4.2.1", "10." and annex clauses like "A.1". Two digits at most, so
# years such as "2022" never look like clause numbers.
CLAUSE_NUMBER = re.compile(r"^(\d{1,2}(?:\.\d{1,2}){0,2}|[A-Z](?:\.\d{1,2}){1,2})\.?\s+\S")
FAQ_NUMBER = re.compile(r"^Q(\d{1,2}(?:\.\d{1,2})?)[:.]\s*")
# Non-bold numbered headings such as "2 Definitions" or "3 Application of Notice":
# a number, then at most five capitalised words (small joining words allowed).
NUMBERED_HEADING = re.compile(r"^(?:\d{1,2}|[IVX]{1,4}\.)\s+[A-Z][a-z]+(?: (?:[A-Z][a-z]+|of|and|the|on)){0,4}$")
# Lines that start a list item or a definition stay on their own line in chunk text.
LIST_ITEM = re.compile(r"^(\([a-z0-9ivx]{1,4}\)|[ivx]{1,4}\.|“|•)")
SENTENCE_END = (".", ";", ":", "?")

DEFAULT_MAX_CHARS = 1200


@dataclass
class Clause:
    section: str | None
    number: str | None  # None for unnumbered text under a heading
    lines: list[Line]


@dataclass
class ChunkText:
    section: str | None
    paragraph: str | None
    part: int
    page: int
    text: str


# ---------------------------------------------------------------- line classification

def is_heading(line: Line, body_size: float) -> bool:
    """Headings are short, never end like a sentence, and are bold or larger than body text.
    A bold line ending in ':' (e.g. "4.2 Security Patches:") is a clause label, not a heading."""
    text = line.text
    if len(text) > 90 or text.endswith((".", ";", ",", ":")):
        return False
    return line.bold or line.size > body_size + 0.5 or bool(NUMBERED_HEADING.match(text))


def parse_number(number: str) -> tuple:
    """'4.2.1' -> (4, 2, 1); 'A.1' -> ('A', 1)."""
    return tuple(int(p) if p.isdigit() else p for p in number.split("."))


def is_next_number(prev: tuple | None, cur: tuple, after_heading: bool) -> bool:
    """Is `cur` a plausible clause number to follow `prev`?

    Valid successors of 4.2.1: 4.2.2, 4.3.1, 5.1.1, 4.3, 5, 5.1 (increment one level,
    later levels restart at 1) and 4.2.1.1 (go one level deeper).
    At the start of a document or a new section, numbering may also restart:
    any number whose later levels are 1 (2.1, 5.1, A.1), or plain 1.
    """
    if (prev is None or after_heading) and (cur == (1,) or (len(cur) > 1 and all(p == 1 for p in cur[1:]))):
        return True
    if prev is None:
        return False
    if cur == prev + (1,):
        return True
    for level in range(min(len(prev), len(cur))):
        if cur[:level] != prev[:level]:
            return False
        if (isinstance(cur[level], int) and isinstance(prev[level], int)
                and cur[level] == prev[level] + 1 and all(p == 1 for p in cur[level + 1:])):
            return True
    return False


# ---------------------------------------------------------------- clause building

def split_into_clauses(lines: list[Line], body_size: float, faq: bool = False) -> list[Clause]:
    clauses: list[Clause] = []
    section: str | None = None
    current: Clause | None = None
    prev_number: tuple | None = None
    after_heading = False

    for line in lines:
        if not faq and is_heading(line, body_size):
            section, current, after_heading = line.text, None, True
            continue

        number = _clause_number(line.text, faq)
        if number and (faq or is_next_number(prev_number, parse_number(number), after_heading)):
            current = Clause(section, number, [line])
            clauses.append(current)
            prev_number, after_heading = parse_number(number), False
        elif current is None:  # unnumbered text directly under a heading
            current = Clause(section, None, [line])
            clauses.append(current)
        else:
            current.lines.append(line)
    return clauses


def _clause_number(text: str, faq: bool) -> str | None:
    pattern = FAQ_NUMBER if faq else CLAUSE_NUMBER
    m = pattern.match(text)
    if not m:
        return None
    return ("Q" + m.group(1)) if faq else m.group(1)


# ---------------------------------------------------------------- clause -> chunk text

def join_lines(lines: list[Line]) -> str:
    """Join wrapped lines with spaces; keep list items and definitions on new lines."""
    out = ""
    for ln in lines:
        if not out:
            out = ln.text
        elif LIST_ITEM.match(ln.text):
            out += "\n" + ln.text
        else:
            out += " " + ln.text
    return out


def split_long(lines: list[Line], max_chars: int) -> list[list[Line]]:
    """Split a long clause into parts, cutting only after a line that ends a sentence/item."""
    parts: list[list[Line]] = [[]]
    size = 0
    for ln in lines:
        if size > 0 and size + len(ln.text) > max_chars and parts[-1][-1].text.endswith(SENTENCE_END):
            parts.append([])
            size = 0
        parts[-1].append(ln)
        size += len(ln.text) + 1
    return parts


def clauses_to_chunks(clauses: list[Clause], footnotes: dict[str, str],
                      max_chars: int = DEFAULT_MAX_CHARS) -> list[ChunkText]:
    chunks = []
    for clause in clauses:
        section = clause.section
        if clause.number and clause.number.startswith("Q"):
            # FAQ: the question itself is the most useful section label.
            section = join_lines(clause.lines).split("?")[0].removeprefix(clause.number).lstrip(":. ") + "?"
        for i, part in enumerate(split_long(clause.lines, max_chars), start=1):
            text = join_lines(part)
            refs = [r for ln in part for r in ln.footnote_refs if r in footnotes]
            for ref in dict.fromkeys(refs):  # keep order, drop duplicates
                text += f"\n[Footnote {ref}] {footnotes[ref]}"
            chunks.append(ChunkText(section, clause.number, i, part[0].page, text))
    return chunks
