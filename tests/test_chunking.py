"""Tests for clause-based chunking and header metadata.

Synthetic tests use neutral placeholder text so they never depend on (or imitate)
regulatory wording. One integration test runs on a real PDF if it is present.
"""

from pathlib import Path

import pytest

from ingest.chunker import (
    clauses_to_chunks,
    is_heading,
    is_next_number,
    parse_number,
    split_into_clauses,
    split_long,
)
from ingest.metadata import extract_metadata, title_case, to_iso
from ingest.pdf_reader import Line

BODY = 11.0


def body(text, page=1, refs=()):
    return Line(text, page, size=BODY, bold=False, footnote_refs=list(refs))


def heading(text, page=1):
    return Line(text, page, size=BODY, bold=True)


# ---------------------------------------------------------------- clause numbering

@pytest.mark.parametrize("prev, cur, after_heading, expected", [
    ("1", "2", False, True),
    ("4", "4.1", False, True),        # one level deeper
    ("4.6", "5.1", False, True),      # next section restarts at .1
    ("4.6", "5", False, True),
    ("4.1.3", "4.2.1", False, True),
    ("4.2", "4.4", False, False),     # skipped a number
    ("3", "12", False, False),        # a wrapped line like "12 months ..."
    ("5.1", "1", True, True),         # numbering may restart under a new heading
    ("15.1.2", "A.1", True, True),    # annex numbering
    ("2", "1", False, False),
])
def test_is_next_number(prev, cur, after_heading, expected):
    assert is_next_number(parse_number(prev), parse_number(cur), after_heading) is expected


def test_first_clause_may_start_at_two_dot_one_after_heading():
    assert is_next_number(None, parse_number("2.1"), after_heading=True)


# ---------------------------------------------------------------- headings

def test_heading_detection():
    assert is_heading(heading("II. Section Two"), BODY)
    assert is_heading(Line("3.1 Larger Heading", 1, size=14.0), BODY)
    assert is_heading(body("2 Second Part"), BODY)               # numbered, not bold
    assert not is_heading(heading("4.2 Item Label:"), BODY)       # bold label ending ':' is a clause
    assert not is_heading(body("5 A sentence that is body text and wraps"), BODY)
    assert not is_heading(body("plain body text"), BODY)


# ---------------------------------------------------------------- clause splitting

def test_one_chunk_per_clause_with_section():
    lines = [
        heading("I. First Part"),
        body("1.1 Alpha text that wraps onto"),
        body("a second line."),
        heading("II. Second Part"),
        body("2.1 Beta text."),
        body("2.2 Gamma text."),
    ]
    clauses = split_into_clauses(lines, BODY)
    assert [(c.section, c.number) for c in clauses] == [
        ("I. First Part", "1.1"),
        ("II. Second Part", "2.1"),
        ("II. Second Part", "2.2"),
    ]
    chunks = clauses_to_chunks(clauses, footnotes={})
    assert chunks[0].text == "1.1 Alpha text that wraps onto a second line."


def test_wrapped_line_starting_with_number_stays_in_clause():
    lines = [
        heading("Part"),
        body("1 Something must happen within"),
        body("12 hours of the event."),   # not clause 12
        body("2 Next clause."),
    ]
    clauses = split_into_clauses(lines, BODY)
    assert [c.number for c in clauses] == ["1", "2"]
    assert "12 hours" in clauses_to_chunks(clauses, {})[0].text


def test_unnumbered_text_under_heading_becomes_its_own_chunk():
    lines = [heading("I. Opening"), body("Unnumbered opening text."), heading("II. Next"), body("2.1 Text.")]
    clauses = split_into_clauses(lines, BODY)
    assert [(c.section, c.number) for c in clauses] == [("I. Opening", None), ("II. Next", "2.1")]


def test_list_items_keep_their_own_lines():
    lines = [heading("Part"), body("1 Lead-in:"), body("(a) first item;"), body("(b) second item.")]
    text = clauses_to_chunks(split_into_clauses(lines, BODY), {})[0].text
    assert text == "1 Lead-in:\n(a) first item;\n(b) second item."


def test_faq_mode_splits_on_question_numbers():
    lines = [body("Q1: First question?"), body("A1: First answer."), body("Q2: Second question?"), body("A2: Answer.")]
    chunks = clauses_to_chunks(split_into_clauses(lines, BODY, faq=True), {})
    assert [c.paragraph for c in chunks] == ["Q1", "Q2"]
    assert chunks[0].section == "First question?"
    assert "A1: First answer." in chunks[0].text


def test_footnotes_attach_to_referencing_clause():
    lines = [heading("Part"), body("1 Text with a reference.", refs=["7"]), body("2 Other text.")]
    chunks = clauses_to_chunks(split_into_clauses(lines, BODY), footnotes={"7": "Explanatory note."})
    assert chunks[0].text.endswith("[Footnote 7] Explanatory note.")
    assert "Footnote" not in chunks[1].text


# ---------------------------------------------------------------- long clauses

def test_long_clause_splits_only_at_sentence_ends():
    lines = [body("x" * 50 + " continues"), body("y" * 50 + ";"), body("z" * 50 + " continues"), body("w" * 50 + ".")]
    parts = split_long(lines, max_chars=80)
    assert len(parts) == 2
    for part in parts:
        assert part[-1].text.endswith((";", "."))  # never cut mid-sentence
    assert sum(len(p) for p in parts) == len(lines)  # nothing lost


def test_short_clause_is_not_split():
    lines = [body("short."), body("also short.")]
    assert len(split_long(lines, max_chars=1000)) == 1


def test_split_parts_are_numbered():
    lines = [heading("Part"), body("1 " + "a" * 60 + ";"), body("b" * 60 + ";"), body("c" * 60 + ".")]
    chunks = clauses_to_chunks(split_into_clauses(lines, BODY), {}, max_chars=70)
    assert [(c.paragraph, c.part) for c in chunks] == [("1", 1), ("1", 2), ("1", 3)]


# ---------------------------------------------------------------- metadata

def test_date_and_title_helpers():
    assert to_iso("9 May 2024") == "2024-05-09"
    assert to_iso("January 2021") == "2021-01"
    assert title_case("NOTICE ON SOMETHING AND MAS IT") == "Notice on Something and MAS IT"


def test_notice_header_metadata():
    lines = [heading(t) for t in [
        "MAS Notice No.: TEST-01",
        "Notice to example entities",
        "Financial Services and Markets Act 2022",
        "Issue Date: 01 March 2024 [Last revised on 2 April 2024]",
        "NOTICE ON EXAMPLE TOPIC",
    ]] + [heading("Introduction"), body("1 Body text.")]
    meta = extract_metadata(lines)
    assert meta.doc_type == "notice"
    assert meta.notice_number == "TEST-01"
    assert meta.applies_to == "Notice to example entities"
    assert meta.issue_date == "2024-03-01"
    assert meta.last_revised == "2024-04-02"
    assert meta.title == "Notice on Example Topic"
    assert lines[meta.body_start].text == "Introduction"


def test_missing_date_is_reported_not_guessed():
    meta = extract_metadata([body("Frequently Asked Questions: Example"), body("Q1: A question?")])
    assert meta.doc_type == "faq" and meta.issue_date is None
    assert any("issue date" in w for w in meta.warnings)


# ---------------------------------------------------------------- real document

REAL_PDF = Path(__file__).resolve().parents[1] / "data" / "raw" / "FSM-N05.pdf"


@pytest.mark.skipif(not REAL_PDF.exists(), reason="corpus PDF not present")
def test_real_notice_parses_every_clause_in_order():
    from ingest.build_chunks import process_pdf

    chunks, warnings = process_pdf(REAL_PDF)
    assert warnings == []
    assert {c.notice_number for c in chunks} == {"FSM-N05"}
    first_parts = [c.paragraph for c in chunks if c.part == 1]
    assert first_parts == [str(n) for n in range(1, 11)]
    assert all(c.issue_date == "2024-05-09" and c.section for c in chunks)
