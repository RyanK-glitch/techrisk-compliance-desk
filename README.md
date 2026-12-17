<div align="center">

# TechRisk Compliance Desk

**Ask what Singapore's technology risk rules require, and see the exact clause that says so.**

A retrieval-augmented generation (RAG) assistant over 27 MAS notices, guidelines and FAQs on
technology risk management. Every answer cites the notice and paragraph it relies on, and the
assistant declines when the documents don't cover a question.

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.162-009688?logo=fastapi&logoColor=white)
![Chroma](https://img.shields.io/badge/Vector_store-Chroma-5A3FC0)
![sentence-transformers](https://img.shields.io/badge/Embeddings-bge--large-FF6F00)
![Gemini](https://img.shields.io/badge/LLM-Gemini_Flash-4285F4?logo=googlegemini&logoColor=white)
![Tests](https://img.shields.io/badge/tests-pytest-0A9EDC?logo=pytest&logoColor=white)

<img src="docs/demo.gif" alt="Demo: asking how soon a bank must notify MAS of an incident, getting a cited answer with an audit trail of retrieved clauses" width="900">

</div>

> **Independent educational project.** Not affiliated with or endorsed by the Monetary Authority
> of Singapore (MAS). Not legal advice.

---

## Why this project

Compliance and IT risk teams at Singapore banks, insurers and payment firms work from a set of
MAS notices that are nearly identical across sectors, plus a 57-page guidelines document and two
FAQs. Finding the clause that actually applies to *your* type of institution is slow, and a
general-purpose chatbot will happily invent a rule. This assistant only answers from the
documents, shows its sources, and lets you check the clause yourself.

## Highlights

- **Clause-aware ingestion.** PDFs are parsed with layout information (font size, bold) so each
  chunk is one numbered clause (`FSM-N05 para 7`, `Guidelines 8.3.2`, `FAQ Q12`) with its notice
  number, title, who it applies to, issue date, section and page. Footnotes are re-attached to the
  clause that references them.
- **Hybrid retrieval with re-ranking.** Dense vector search (bge-large in Chroma) and BM25 keyword
  search are merged with reciprocal rank fusion, then a cross-encoder re-ranks the top candidates.
  The three setups are switchable with one setting so they can be compared.
- **Citations enforced in code, not just in the prompt.** The model must cite a numbered source
  after every factual sentence. The server drops citations that don't match a retrieved clause
  and replaces any uncited answer with a refusal.
- **Honest refusals.** Out-of-scope questions ("minimum capital adequacy ratio?") get a clear
  "the documents do not cover this" instead of a guess. This is covered by tests.
- **Audit trail in the UI.** Each answer shows every clause that was retrieved, its re-ranker
  score and whether it was cited. The near-identical sector notices are a real retrieval problem,
  and this makes it visible.
- **Swappable LLM.** One small interface (`api/llm.py`) with Gemini and local Ollama backends;
  no provider-specific code anywhere else.
- **Measured, not guessed.** An evaluation harness scores all three retrieval setups with RAGAS
  (faithfulness, answer relevancy, context precision, context recall) on 42 questions with
  reference answers written from the documents.

## How it works

```mermaid
flowchart LR
    Q[Question] --> E[Embed query<br/>bge-large-en-v1.5]
    E --> V[Vector search<br/>Chroma, top 20]
    Q --> B[BM25 keyword search<br/>top 20]
    V --> F[Reciprocal rank fusion]
    B --> F
    F --> R[Cross-encoder re-rank<br/>top 5]
    R --> L[LLM answers from<br/>the 5 clauses only]
    L --> C{Citations valid?}
    C -- yes --> A[Cited answer +<br/>audit trail]
    C -- no --> X[Refusal]
```

| Setup | What happens |
|---|---|
| `vector` | Embed the query and take the 5 nearest clauses |
| `hybrid` | Top 20 from vector search and top 20 from BM25, merged with reciprocal rank fusion |
| `hybrid_rerank` | The fused candidates re-scored by a cross-encoder (`ms-marco-MiniLM-L6-v2`); best 5 kept |

<table>
<tr>
<td width="68%"><img src="docs/screenshot-dark.png" alt="Desktop view in dark mode: answer card, audit trail table and cited clause record"></td>
<td width="32%"><img src="docs/screenshot-phone.png" alt="Phone view: cited answer with its source"></td>
</tr>
</table>

## Evaluation

`python -m eval.run_eval` answers 42 questions (14 on notices, 16 on FAQs, 14 on the Guidelines)
with each retrieval setup and scores them with RAGAS. The judge model is configurable (any
OpenAI-compatible endpoint, local Ollama by default) and its replies are cached, so the table can
be reproduced with one command.

**Status:** the harness is complete and tested on a sample; the full results table will be added
here once the run on the full question set is finished.

## Tech stack

| Area | Choice |
|---|---|
| Parsing | pdfplumber (chosen over pypdf, which split words in justified text) |
| Embeddings and re-ranking | sentence-transformers: `BAAI/bge-large-en-v1.5`, `cross-encoder/ms-marco-MiniLM-L6-v2` |
| Vector store | Chroma (persistent, cosine) |
| Keyword search | rank_bm25 |
| LLM | Google Gemini Flash, or a local model through Ollama |
| Backend | FastAPI |
| Frontend | Plain HTML, CSS and JavaScript (no framework, no build step) |
| Container | Docker (CPU-only PyTorch, models baked in, non-root, health check) |
| Evaluation | RAGAS |
| Tests | pytest |

## Getting started

Requires Python 3.11.

```bash
git clone https://github.com/RyanK-glitch/techrisk-compliance-desk.git
cd techrisk-compliance-desk
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

**1. Get the documents.** The MAS PDFs are not included in this repository (see
[Data and licensing](#data-and-licensing)). Download the 27 documents listed in
[`data/SOURCES.md`](data/SOURCES.md) from mas.gov.sg into `data/raw/`.

**2. Build the index.**

```bash
python -m ingest.build_chunks      # PDFs -> data/chunks.jsonl (prints a parse report)
python -m retrieval.build_index    # embeds the chunks into Chroma
python -m retrieval.search "How soon must a bank report a relevant incident?" --mode hybrid_rerank
```

**3. Run the app.**

```bash
cp .env.example .env               # add your GEMINI_API_KEY, or set LLM_PROVIDER=ollama
set -a; source .env; set +a
uvicorn api.main:app --port 8000   # UI at http://localhost:8000, API docs at /docs
```

Or run it in Docker (the image holds the code, models and search index; keep it in a private registry):

```bash
docker compose up --build          # see README.Docker.md
```

**4. Evaluate** (optional):

```bash
pip install -r requirements-eval.txt
python -m eval.run_eval            # writes eval/results/results.md
```

## Project structure

```
ingest/       PDF -> clause chunks with metadata (reader, metadata, chunker, CLI)
retrieval/    vector store, BM25, rank fusion, cross-encoder, the three setups, CLI search
api/          LLM interface, answering with citations and refusals, FastAPI app
app/          web UI (index.html, styles.css, app.js)
eval/         42-question evaluation set and the RAGAS runner
tests/        chunking, fusion, refusal, citation and API tests
data/         SOURCES.md lists the documents; PDFs and generated files are not committed
```

## Testing

```bash
pip install -r requirements-dev.txt
python -m pytest
```

Tests cover clause numbering and chunking, reciprocal rank fusion, BM25, citation parsing,
out-of-scope refusal (with a fake LLM, plus live tests that run when an LLM is reachable) and the
API. Tests that need the MAS PDFs or a model are skipped automatically when those are absent.

## Design decisions

- **Clause-level chunks.** Regulations are cited by paragraph, so chunks follow the documents' own
  numbering. A clause number is only accepted if it is a plausible next number, which stops a
  wrapped line such as "12 months…" from being read as clause 12.
- **Context in the indexed text.** The 12 technology risk notices are almost word-for-word
  identical across sectors, so each chunk is indexed with its notice number and "Notice to banks…"
  line. A question that names an institution type then finds the right notice.
- **Rank fusion instead of score blending.** BM25 scores and cosine similarities live on different
  scales; reciprocal rank fusion only uses positions, so no tuning is needed.
- **Fair evaluation.** The judge sees each source with the same header the answering model saw,
  and scores the answer with citation labels removed. Otherwise it counts each label as an extra,
  unsupported claim.
- **No official branding.** The UI uses an original emblem. The MAS logo is protected by MAS's
  terms of use, the State Crest is restricted under the National Symbols Act 2022, and bank logos
  are trademarks.

## Data and licensing

The source documents are public MAS notices, guidelines and FAQs. MAS's terms of use do not allow
republishing its content without permission, so the PDFs, the extracted text and the vector index
are **not** included in this repository. `data/SOURCES.md` lists every document so you can
download them yourself.

## Roadmap

- Full RAGAS results table for the three retrieval setups
- Cloud deployment (Docker Hub + Azure)

## Author

Built by **[RyanK-glitch](https://github.com/RyanK-glitch)** as a portfolio project.
