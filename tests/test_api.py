"""Tests for the FastAPI app, using a fake retriever and fake LLM (no models are loaded).

TestClient is used without a `with` block, so the start-up hook that loads the real
models never runs; the fakes are put on app.state directly.
"""

import pytest
from fastapi.testclient import TestClient

from api.answer import REFUSAL
from api.main import app
from tests.test_answer import CHUNKS, FakeLLM, FakeRetriever


class FakeSettings:
    mode = "hybrid_rerank"


class FakeRetrieverWithSettings(FakeRetriever):
    settings = FakeSettings()


class FailingLLM:
    name = "failing"

    def generate(self, system, prompt):
        raise RuntimeError("Gemini daily request quota reached for test-model.")


@pytest.fixture
def client():
    app.state.retriever = FakeRetrieverWithSettings()
    app.state.llm = FakeLLM("A requirement applies [1].")
    return TestClient(app)


def test_health(client):
    assert client.get("/health").json() == {"status": "ok"}


def test_query_returns_cited_answer(client):
    body = client.post("/query", json={"question": "What applies?"}).json()
    assert body["refused"] is False
    assert body["answer"] == "A requirement applies [TEST-01, para 1]."
    assert body["mode"] == "hybrid_rerank"
    citation = body["citations"][0]
    assert citation["label"] == "TEST-01, para 1"
    assert citation["applies_to"] == "Notice to example entities"
    assert citation["text"] == CHUNKS[0]["text"]


def test_out_of_scope_question_is_refused_through_the_api(client):
    app.state.llm = FakeLLM(REFUSAL)
    body = client.post("/query", json={"question": "Who won the World Cup?"}).json()
    assert body["answer"] == REFUSAL and body["refused"] is True and body["citations"] == []
    assert not any(r["cited"] for r in body["retrieved"])  # retrieved, but nothing cited


def test_audit_trail_lists_every_retrieved_chunk_and_marks_the_cited_one(client):
    body = client.post("/query", json={"question": "What applies?"}).json()
    assert [(r["number"], r["label"], r["cited"]) for r in body["retrieved"]] == [
        (1, "TEST-01, para 1", True),
        (2, "TEST-02, para 2", False),
    ]


@pytest.mark.parametrize("payload", [{"question": "hi"}, {"question": "x" * 501}, {"question": "Valid?", "mode": "magic"}, {}])
def test_invalid_requests_are_rejected(client, payload):
    assert client.post("/query", json=payload).status_code == 422


def test_llm_failure_returns_readable_503(client):
    app.state.llm = FailingLLM()
    response = client.post("/query", json={"question": "What applies?"})
    assert response.status_code == 503
    assert "quota" in response.json()["detail"]


def test_web_ui_is_served_at_root(client):
    response = client.get("/")
    assert response.status_code == 200
    assert "TechRisk Compliance Desk" in response.text
    assert "Not affiliated with" in response.text  # the independence disclaimer must stay on the page
    assert client.get("/app.js").status_code == 200
