"""Tests for answering: out-of-scope refusal and citation handling.

Unit tests use a fake LLM and a fake retriever, so they are fast and need no API key.
The live test runs the real pipeline when an LLM is reachable, and is skipped otherwise.
"""

import os
import urllib.request
from pathlib import Path

import pytest

from api.answer import REFUSAL, SYSTEM_PROMPT, answer_question, build_prompt, parse_reply, strip_citations
from retrieval.retriever import Result


def chunk(n, notice="TEST-01", paragraph=None, text="Placeholder clause text."):
    return {
        "chunk_id": f"c{n}", "doc_type": "notice", "notice_number": notice, "title": "Test Notice",
        "applies_to": "Notice to example entities", "issue_date": "2024-01-01",
        "section": "Part A", "paragraph": paragraph or str(n), "source_file": "test.pdf", "page": 1, "text": text,
    }


CHUNKS = [chunk(1), chunk(2, notice="TEST-02")]


class FakeRetriever:
    def search(self, question, mode=None):
        return [Result(c, 1.0) for c in CHUNKS]


class FakeLLM:
    name = "fake"

    def __init__(self, reply):
        self.reply = reply
        self.prompts = []

    def generate(self, system, prompt):
        self.prompts.append((system, prompt))
        return self.reply


# ---------------------------------------------------------------- refusal

def test_model_refusal_is_returned_as_refusal_with_no_citations():
    answer = answer_question("Who won the World Cup?", FakeRetriever(), FakeLLM(REFUSAL))
    assert answer.refused
    assert answer.text == REFUSAL
    assert answer.citations == []


def test_uncited_answer_is_treated_as_refusal():
    # An answer with no citation cannot be checked against the documents, so it is not shown.
    answer = parse_reply("q", "Something confident but unsupported.", CHUNKS)
    assert answer.refused and answer.text == REFUSAL


def test_citations_to_sources_that_do_not_exist_are_not_trusted():
    answer = parse_reply("q", "A claim that cites a source that was never retrieved [7].", CHUNKS)
    assert answer.refused


def test_prompt_tells_the_model_how_to_decline():
    assert REFUSAL in SYSTEM_PROMPT
    assert "ONLY the numbered sources" in SYSTEM_PROMPT


# ---------------------------------------------------------------- citations

def test_citation_numbers_become_notice_and_paragraph_labels():
    answer = parse_reply("q", "First fact [1]. Second fact [2][1].", CHUNKS)
    assert not answer.refused
    assert answer.text == "First fact [TEST-01, para 1]. Second fact [TEST-02, para 2][TEST-01, para 1]."
    assert [(c.number, c.notice, c.section) for c in answer.citations] == [(1, "TEST-01", "Part A"), (2, "TEST-02", "Part A")]


def test_invalid_citation_numbers_are_removed_but_valid_ones_kept():
    answer = parse_reply("q", "Fact [1][9].", CHUNKS)
    assert answer.text == "Fact [TEST-01, para 1]."
    assert [c.number for c in answer.citations] == [1]


def test_strip_citations_leaves_only_the_claims():
    assert strip_citations("Fact one [TEST-01, para 1]. Fact two [TEST-02, para 2][TEST-01, para 1].") == "Fact one. Fact two."


def test_prompt_contains_numbered_sources_with_metadata():
    prompt = build_prompt("What applies?", CHUNKS)
    assert "[1] TEST-01, para 1" in prompt and "[2] TEST-02, para 2" in prompt
    assert "Notice to example entities" in prompt
    assert prompt.endswith("Question: What applies?")


# ---------------------------------------------------------------- live (real retriever + real LLM)

def _llm_available() -> bool:
    if not Path("data/chroma").exists():
        return False
    if os.environ.get("LLM_PROVIDER", "gemini") == "gemini":
        return bool(os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY"))
    try:
        urllib.request.urlopen(os.environ.get("OLLAMA_URL", "http://localhost:11434") + "/api/version", timeout=2)
        return True
    except OSError:
        return False


@pytest.mark.skipif(not _llm_available(), reason="no LLM reachable (set GEMINI_API_KEY, or LLM_PROVIDER=ollama with Ollama running)")
@pytest.mark.parametrize("question", [
    "Who won the 2018 FIFA World Cup?",
    "What is the minimum capital adequacy ratio for Singapore banks?",  # finance, but not in these documents
])
def test_live_out_of_scope_question_is_declined(question):
    from api.llm import get_llm
    from retrieval.retriever import Retriever

    answer = answer_question(question, Retriever(), get_llm())
    assert answer.refused, f"expected a refusal, got: {answer.text}"
