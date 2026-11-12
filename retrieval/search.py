"""Query the index from the command line and print the top chunks with their sources.

Usage:
    python -m retrieval.search "How soon must a bank report a relevant incident?"
    python -m retrieval.search "..." --mode vector        # vector | hybrid | hybrid_rerank
    RETRIEVAL_MODE=hybrid python -m retrieval.search "..."
"""

from __future__ import annotations

import argparse
import textwrap

from retrieval.chunks import source_label
from retrieval.config import MODES, Settings
from retrieval.retriever import Retriever


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("query")
    parser.add_argument("--mode", choices=MODES, help="overrides RETRIEVAL_MODE")
    parser.add_argument("-k", "--top-k", type=int, default=5)
    args = parser.parse_args()

    settings = Settings()
    mode = args.mode or settings.mode
    results = Retriever(settings).search(args.query, mode=mode, top_k=args.top_k)

    print(f"\nQuery: {args.query}\nMode:  {mode}\n")
    for rank, r in enumerate(results, start=1):
        c = r.chunk
        print(f"[{rank}] {source_label(c)}   (score {r.score:.4f})")
        print(f"    {c['title']}" + (f" | {c['applies_to']}" if c["applies_to"] else ""))
        print(f"    Section: {c['section']} | page {c['page']} of {c['source_file']}")
        snippet = textwrap.shorten(c["text"], width=300, placeholder=" ...")
        print(textwrap.indent(textwrap.fill(snippet, width=96), "    "), end="\n\n")


if __name__ == "__main__":
    main()
