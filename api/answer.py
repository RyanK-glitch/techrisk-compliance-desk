"""Answer a question from retrieved chunks only, with a citation on every claim.

Flow:
  1. Retrieve the top 5 chunks.
  2. Number them [1]..[5] in the prompt; the model must cite these numbers.
  3. Check the reply in code:
       - the model's refusal sentence          -> refused answer
       - no valid citation at all              -> refused (an uncited answer cannot be trusted)
       - citation numbers that don't exist     -> removed
       - valid numbers                         -> replaced by "[FSM-N05, para 7]"-style labels
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from api.llm import LLM
from retrieval.chunks import Chunk, source_label
from retrieval.retriever import Retriever

REFUSAL = "The supplied MAS documents do not cover this question, so I cannot answer it."

SYSTEM_PROMPT = f"""You answer questions about Singapore MAS (Monetary Authority of Singapore) \
technology risk management notices, guidelines and FAQs.

Rules:
1. Use ONLY the numbered sources in the user message. Never use outside knowledge.
2. Every sentence that states a fact must end with the number(s) of the source(s) that \
support it, in square brackets, e.g. [1] or [2][3].
3. If the sources do not contain the answer, reply with exactly this sentence and nothing else:
{REFUSAL}
4. Several sources may state the same rule for different types of financial institution. \
If the question names an institution type, answer for that type. Otherwise say which \
institutions the rule applies to.
5. Copy numbers, time limits and defined terms exactly as the sources write them.
6. If a source says a notice has been cancelled, say so.
7. Be concise: a few sentences, or a short list when the sources list several items."""


@dataclass
class Citation:
    number: int
    label: str            # e.g. "FSM-N05, para 7"
    notice: str           # notice number, or document title for guidelines/FAQs
    section: str | None
    paragraph: str | None
    title: str | None
    applies_to: str | None
    issue_date: str | None
    source_file: str
    page: int
    text: str

    @classmethod
    def from_chunk(cls, number: int, chunk: Chunk) -> "Citation":
        return cls(
            number=number, label=source_label(chunk), notice=chunk["notice_number"] or chunk["title"],
            section=chunk["section"], paragraph=chunk["paragraph"], title=chunk["title"],
            applies_to=chunk["applies_to"], issue_date=chunk["issue_date"],
            source_file=chunk["source_file"], page=chunk["page"], text=chunk["text"],
        )


@dataclass
class Retrieved:
    """One retrieved chunk, for the UI's audit trail."""
    number: int           # its [n] number in the prompt (and in any citation of it)
    label: str
    applies_to: str | None
    title: str | None
    score: float          # meaning depends on the retrieval mode (see retrieval.retriever.Result)
    cited: bool


@dataclass
class Answer:
    question: str
    text: str
    refused: bool
    citations: list[Citation] = field(default_factory=list)
    contexts: list[str] = field(default_factory=list)  # the sources exactly as the LLM saw them (used by evaluation)
    retrieved: list[Retrieved] = field(default_factory=list)


def format_source(number: int, chunk: Chunk) -> str:
    header = f"[{number}] {source_label(chunk)} | {chunk['title']}"
    if chunk["applies_to"]:
        header += f" | {chunk['applies_to']}"
    if chunk["issue_date"]:
        header += f" | issued {chunk['issue_date']}"
    if chunk["section"]:
        header += f"\nSection: {chunk['section']}"
    return f"{header}\n{chunk['text']}"


def build_prompt(question: str, chunks: list[Chunk]) -> str:
    sources = "\n\n".join(format_source(i, c) for i, c in enumerate(chunks, start=1))
    return f"Sources:\n\n{sources}\n\nQuestion: {question}"


def is_refusal(text: str) -> bool:
    return "do not cover this question" in text.lower()


def parse_reply(question: str, reply: str, chunks: list[Chunk]) -> Answer:
    contexts = [format_source(i, c) for i, c in enumerate(chunks, start=1)]
    valid = {n for n in map(int, re.findall(r"\[(\d+)\]", reply)) if 1 <= n <= len(chunks)}

    if not valid:  # covers both the refusal sentence and an uncited (unverifiable) answer
        return Answer(question, REFUSAL, refused=True, contexts=contexts)

    def relabel(match: re.Match) -> str:
        n = int(match.group(1))
        return f"[{source_label(chunks[n - 1])}]" if n in valid else ""

    text = re.sub(r"\[(\d+)\]", relabel, reply).strip()
    citations = [Citation.from_chunk(n, chunks[n - 1]) for n in sorted(valid)]
    return Answer(question, text, refused=False, citations=citations, contexts=contexts)


def strip_citations(text: str) -> str:
    """'Fact [FSM-N05, para 7].' -> 'Fact.'  Used when scoring the claims alone."""
    return re.sub(r"\s*\[[^\[\]]+\]", "", text)


def answer_question(question: str, retriever: Retriever, llm: LLM, mode: str | None = None) -> Answer:
    results = retriever.search(question, mode=mode)
    chunks = [r.chunk for r in results]
    reply = llm.generate(SYSTEM_PROMPT, build_prompt(question, chunks))
    answer = parse_reply(question, reply, chunks)
    cited = {c.number for c in answer.citations}
    answer.retrieved = [
        Retrieved(n, source_label(r.chunk), r.chunk["applies_to"], r.chunk["title"], round(float(r.score), 4), n in cited)
        for n, r in enumerate(results, start=1)
    ]
    return answer
