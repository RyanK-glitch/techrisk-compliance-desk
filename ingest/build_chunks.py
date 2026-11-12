"""Turn a folder of MAS PDFs into one JSONL file of chunks with metadata.

Usage:
    python -m ingest.build_chunks                      # data/raw -> data/chunks.jsonl
    python -m ingest.build_chunks --raw DIR --out FILE

Prints a parse report listing every document and any problems found, so a bad
parse is visible rather than silently ending up in the index.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

from ingest.chunker import DEFAULT_MAX_CHARS, clauses_to_chunks, split_into_clauses
from ingest.metadata import extract_metadata
from ingest.pdf_reader import read_pdf


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    doc_type: str
    notice_number: str | None
    title: str | None
    applies_to: str | None
    issue_date: str | None
    last_revised: str | None
    section: str | None
    paragraph: str | None
    part: int
    page: int
    source_file: str
    text: str


def process_pdf(path: Path, max_chars: int = DEFAULT_MAX_CHARS) -> tuple[list[Chunk], list[str]]:
    content = read_pdf(path)
    meta = extract_metadata(content.lines)
    warnings = content.warnings + meta.warnings
    if meta.doc_type == "unknown":
        return [], warnings + ["skipped"]

    body = content.lines[meta.body_start:]
    clauses = split_into_clauses(body, content.body_size, faq=meta.doc_type == "faq")
    pieces = clauses_to_chunks(clauses, content.footnotes, max_chars)

    attached = {r for ln in body for r in ln.footnote_refs}
    unattached = sorted(set(content.footnotes) - attached, key=int)
    if unattached:
        warnings.append(f"footnotes not linked to any clause: {', '.join(unattached)}")
    if not pieces:
        warnings.append("no chunks produced")

    doc_id = path.stem
    chunks = []
    for n, p in enumerate(pieces):
        chunk_id = f"{doc_id}::{p.paragraph or 'text'}::{p.part}::{n}"
        chunks.append(Chunk(
            chunk_id=chunk_id, doc_id=doc_id, doc_type=meta.doc_type,
            notice_number=meta.notice_number, title=meta.title, applies_to=meta.applies_to,
            issue_date=meta.issue_date, last_revised=meta.last_revised,
            section=p.section, paragraph=p.paragraph, part=p.part, page=p.page,
            source_file=path.name, text=p.text,
        ))
    return chunks, warnings


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--raw", type=Path, default=Path("data/raw"), help="folder of PDFs")
    parser.add_argument("--out", type=Path, default=Path("data/chunks.jsonl"), help="output JSONL file")
    parser.add_argument("--max-chars", type=int, default=DEFAULT_MAX_CHARS)
    args = parser.parse_args()

    pdfs = sorted(args.raw.glob("*.pdf"))
    if not pdfs:
        raise SystemExit(f"No PDFs found in {args.raw}")

    all_chunks: list[Chunk] = []
    problems = 0
    print(f"{'file':<55} {'type':<10} {'number':<10} {'date':<10} chunks")
    for pdf in pdfs:
        chunks, warnings = process_pdf(pdf, args.max_chars)
        all_chunks.extend(chunks)
        first = chunks[0] if chunks else None
        number = (first.notice_number or "-")[:10] if first else "-"
        print(f"{pdf.name[:55]:<55} {first.doc_type if first else '-':<10} {number:<10} "
              f"{(first.issue_date or '-') if first else '-':<10} {len(chunks)}")
        for w in warnings:
            problems += 1
            print(f"    WARNING: {w}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as f:
        for c in all_chunks:
            f.write(json.dumps(asdict(c), ensure_ascii=False) + "\n")
    print(f"\nWrote {len(all_chunks)} chunks from {len(pdfs)} PDFs to {args.out} ({problems} warnings)")


if __name__ == "__main__":
    main()
