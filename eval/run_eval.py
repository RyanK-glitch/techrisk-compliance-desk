"""Score the three retrieval setups with RAGAS and write a results table.

Usage:
    python -m eval.run_eval                 # all 42 questions, all three setups
    python -m eval.run_eval --limit 3       # quick smoke test

For every setup (vector, hybrid, hybrid_rerank) and every question in
eval/questions.jsonl:
  1. answer it with the normal pipeline (api.answer.answer_question)
  2. score the answer with four RAGAS metrics:
       faithfulness       are the answer's claims supported by the retrieved chunks?
       answer_relevancy   does the answer address the question?
       context_precision  are the relevant chunks ranked near the top?
       context_recall     do the retrieved chunks contain what the reference answer needs?

Answer LLM: whatever LLM_PROVIDER / LLM_MODEL select (see api/llm.py).
Judge LLM:  any OpenAI-compatible endpoint, set by
    JUDGE_MODEL             default qwen3:8b
    JUDGE_BASE_URL          default http://localhost:11434/v1   (Ollama)
    JUDGE_API_KEY           default "ollama" (Ollama ignores it)
    JUDGE_REASONING_EFFORT  default "none" (turns off qwen3 "thinking"); set empty to omit

Judge replies are cached in eval/.ragas_cache, so re-running is fast.
Outputs go to eval/results/: results.md, results.csv, and per-question answers and scores.
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import math
import os
import time
from dataclasses import asdict
from pathlib import Path

from api.answer import answer_question, strip_citations
from api.llm import get_llm
from retrieval.config import MODES, Settings
from retrieval.retriever import Retriever

QUESTIONS = Path("eval/questions.jsonl")
RESULTS = Path("eval/results")
METRICS = ("faithfulness", "answer_relevancy", "context_precision", "context_recall")


def load_questions(limit: int | None) -> list[dict]:
    with QUESTIONS.open(encoding="utf-8") as f:
        questions = [json.loads(line) for line in f]
    return questions[:limit] if limit else questions


def make_metrics(settings: Settings) -> dict:
    """Build the RAGAS metric objects with the judge LLM and embeddings."""
    from openai import AsyncOpenAI
    from ragas.cache import DiskCacheBackend
    from ragas.embeddings import HuggingFaceEmbeddings
    from ragas.llms import llm_factory
    from ragas.metrics.collections import AnswerRelevancy, ContextPrecision, ContextRecall, Faithfulness

    client = AsyncOpenAI(
        base_url=os.environ.get("JUDGE_BASE_URL", "http://localhost:11434/v1"),
        api_key=os.environ.get("JUDGE_API_KEY", "ollama"),
    )
    extra = {}
    if effort := os.environ.get("JUDGE_REASONING_EFFORT", "none"):
        extra["reasoning_effort"] = effort
    judge = llm_factory(
        os.environ.get("JUDGE_MODEL", "qwen3:8b"),
        client=client,
        cache=DiskCacheBackend(cache_dir="eval/.ragas_cache"),
        temperature=0,
        **extra,
    )
    embeddings = HuggingFaceEmbeddings(model=settings.embedding_model)
    return {
        "faithfulness": Faithfulness(llm=judge),
        "answer_relevancy": AnswerRelevancy(llm=judge, embeddings=embeddings),
        "context_precision": ContextPrecision(llm=judge),
        "context_recall": ContextRecall(llm=judge),
    }


async def score_one(metrics: dict, q: dict, answer: dict, limiter: asyncio.Semaphore) -> dict:
    """Run the four metrics for one answer. A failed judge call is recorded as NaN, not a crash.

    The judge sees the answer without its "[FSM-N05, para 7]" labels. Otherwise it treats
    each label as an extra claim ("this is stated in FSM-N05") and marks it unsupported.
    Citations are checked separately in code: api.answer.parse_reply only keeps
    citation numbers that point at a retrieved source.
    """
    response = strip_citations(answer["text"])
    inputs = {
        "faithfulness": dict(user_input=q["question"], response=response, retrieved_contexts=answer["contexts"]),
        "answer_relevancy": dict(user_input=q["question"], response=response),
        "context_precision": dict(user_input=q["question"], reference=q["reference"], retrieved_contexts=answer["contexts"]),
        "context_recall": dict(user_input=q["question"], retrieved_contexts=answer["contexts"], reference=q["reference"]),
    }
    scores = {}
    for name in METRICS:
        async with limiter:
            try:
                scores[name] = float((await metrics[name].ascore(**inputs[name])).value)
            except Exception as e:  # judge returned unparseable output, timed out, etc.
                print(f"    {q['id']} {name}: judge failed ({type(e).__name__})")
                scores[name] = math.nan
    return scores


def mean(values: list[float]) -> float:
    ok = [v for v in values if not math.isnan(v)]
    return sum(ok) / len(ok) if ok else math.nan


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


async def main_async(args: argparse.Namespace) -> None:
    settings = Settings()
    questions = load_questions(args.limit)
    retriever = Retriever(settings)
    llm = get_llm()
    metrics = make_metrics(settings)
    limiter = asyncio.Semaphore(args.concurrency)
    RESULTS.mkdir(parents=True, exist_ok=True)

    summary = []
    for mode in args.modes:
        start = time.perf_counter()
        print(f"\n=== {mode}: answering {len(questions)} questions with {llm.name}")
        answers = [asdict(answer_question(q["question"], retriever, llm, mode=mode)) for q in questions]
        write_jsonl(RESULTS / f"answers_{mode}.jsonl", [{"id": q["id"], **a} for q, a in zip(questions, answers)])

        print(f"=== {mode}: scoring with RAGAS")
        scores = await asyncio.gather(*(score_one(metrics, q, a, limiter) for q, a in zip(questions, answers)))
        write_jsonl(RESULTS / f"scores_{mode}.jsonl", [{"id": q["id"], **s} for q, s in zip(questions, scores)])

        row = {"setup": mode, **{m: mean([s[m] for s in scores]) for m in METRICS}}
        row["refused"] = sum(a["refused"] for a in answers)
        row["judge_failures"] = sum(math.isnan(s[m]) for s in scores for m in METRICS)
        summary.append(row)
        print(f"=== {mode}: done in {time.perf_counter() - start:.0f}s")

    write_table(summary, n_questions=len(questions), answer_llm=llm.name)


def write_table(summary: list[dict], n_questions: int, answer_llm: str) -> None:
    with (RESULTS / "results.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)

    judge = os.environ.get("JUDGE_MODEL", "qwen3:8b")
    lines = [
        f"# Retrieval evaluation ({n_questions} questions)",
        "",
        f"Answer LLM: `{answer_llm}` · Judge LLM: `{judge}` · Embeddings: `{Settings().embedding_model}`",
        "",
        "| Setup | Faithfulness | Answer relevancy | Context precision | Context recall | Refused | Judge failures |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in summary:
        cells = " | ".join(f"{r[m]:.3f}" for m in METRICS)
        lines.append(f"| {r['setup']} | {cells} | {r['refused']}/{n_questions} | {r['judge_failures']} |")
    lines += ["", "Scores are means over questions (0 to 1, higher is better); failed judge calls are excluded."]
    (RESULTS / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n" + "\n".join(lines))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--modes", nargs="+", choices=MODES, default=list(MODES))
    parser.add_argument("--limit", type=int, help="only the first N questions (for a quick check)")
    parser.add_argument("--concurrency", type=int, default=4, help="parallel judge calls")
    asyncio.run(main_async(parser.parse_args()))


if __name__ == "__main__":
    main()
