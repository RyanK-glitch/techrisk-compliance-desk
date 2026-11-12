"""FastAPI backend: the /query endpoint plus the static web UI in app/.

Run locally:
    uvicorn api.main:app --port 8000
then open http://localhost:8000 (UI) or http://localhost:8000/docs (API docs).

The embedding model, re-ranker and LLM client are created once at start-up
(they take several seconds to load) and shared by every request.
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException, Request
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from api.answer import answer_question
from api.llm import get_llm
from retrieval.retriever import Retriever

APP_DIR = Path(__file__).resolve().parents[1] / "app"


class QueryRequest(BaseModel):
    question: str = Field(min_length=3, max_length=500)
    mode: Literal["vector", "hybrid", "hybrid_rerank"] | None = None  # default: RETRIEVAL_MODE


class CitationOut(BaseModel):
    number: int
    label: str
    notice: str
    section: str | None
    paragraph: str | None
    title: str | None
    applies_to: str | None
    issue_date: str | None
    source_file: str
    page: int
    text: str


class RetrievedOut(BaseModel):
    number: int
    label: str
    applies_to: str | None
    title: str | None
    score: float
    cited: bool


class QueryResponse(BaseModel):
    answer: str
    refused: bool
    citations: list[CitationOut]
    retrieved: list[RetrievedOut]  # every chunk the LLM was shown, for the audit trail
    mode: str


@asynccontextmanager
async def lifespan(app: FastAPI):
    retriever = Retriever()
    retriever.search("warm-up query")  # loads the embedding and re-ranking models now, not on the first user request
    app.state.retriever = retriever
    app.state.llm = get_llm()
    yield


app = FastAPI(title="MAS Technology Risk Assistant", lifespan=lifespan)


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/query", response_model=QueryResponse)
def query(body: QueryRequest, request: Request) -> QueryResponse:
    # A plain (non-async) function: FastAPI runs it in a worker thread, so the slow
    # model and LLM calls do not block other requests.
    retriever: Retriever = request.app.state.retriever
    mode = body.mode or retriever.settings.mode
    try:
        answer = answer_question(body.question, retriever, request.app.state.llm, mode=mode)
    except RuntimeError as e:  # our own readable errors, e.g. quota reached
        raise HTTPException(status_code=503, detail=str(e)) from e
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"The language model request failed ({type(e).__name__}).") from e
    return QueryResponse(
        answer=answer.text,
        refused=answer.refused,
        citations=[CitationOut(**asdict(c)) for c in answer.citations],
        retrieved=[RetrievedOut(**asdict(r)) for r in answer.retrieved],
        mode=mode,
    )


# Mounted last so the API routes above take precedence over static files.
app.mount("/", StaticFiles(directory=APP_DIR, html=True), name="ui")
