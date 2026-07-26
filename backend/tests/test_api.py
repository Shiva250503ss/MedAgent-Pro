"""API integration tests using FastAPI's TestClient.

Downstream dependencies are overridden with fakes so these run offline.
"""

from __future__ import annotations

import pytest
from app.api.routes import retriever_dep, store_dep
from app.main import app
from app.rag.retrieve import Retriever
from fastapi.testclient import TestClient


@pytest.fixture
def client(fake_store, fake_embedder, fake_reranker):
    """TestClient with retrieval dependencies faked out."""
    retriever = Retriever(store=fake_store, embedder=fake_embedder, reranker=fake_reranker)

    app.dependency_overrides[retriever_dep] = lambda: retriever
    app.dependency_overrides[store_dep] = lambda: fake_store

    # Rate limiting would otherwise make repeated test runs flaky.
    app.state.limiter.enabled = False

    with TestClient(app) as c:
        yield c

    app.dependency_overrides.clear()
    app.state.limiter.enabled = True


class TestSystemRoutes:
    def test_root(self, client: TestClient) -> None:
        r = client.get("/")
        assert r.status_code == 200
        assert r.json()["service"] == "MedAgent Pro"

    def test_health(self, client: TestClient) -> None:
        r = client.get("/api/v1/health")
        assert r.status_code == 200
        assert r.json()["status"] == "ok"

    def test_health_does_not_require_dependencies(self, client: TestClient) -> None:
        # Liveness must stay green even when Qdrant/Ollama are down.
        assert client.get("/api/v1/health").status_code == 200

    def test_system_info_exposes_model_name(self, client: TestClient) -> None:
        r = client.get("/api/v1/system/info")
        assert r.status_code == 200
        body = r.json()
        # The UI header depends on this field being present.
        assert body["model_name"]
        assert body["embedding_model"] == "BAAI/bge-m3"

    def test_request_id_header_returned(self, client: TestClient) -> None:
        r = client.get("/api/v1/health")
        assert r.headers.get("x-request-id")

    def test_request_id_is_echoed_when_supplied(self, client: TestClient) -> None:
        r = client.get("/api/v1/health", headers={"x-request-id": "abc-123"})
        assert r.headers["x-request-id"] == "abc-123"


class TestSearchRoute:
    def test_search_returns_sources(self, client: TestClient) -> None:
        r = client.post("/api/v1/search", json={"query": "persistent cough"})
        assert r.status_code == 200
        body = r.json()
        assert body["count"] >= 1
        assert body["sources"]

    def test_sources_carry_citations(self, client: TestClient) -> None:
        r = client.post("/api/v1/search", json={"query": "chest pain"})
        for src in r.json()["sources"]:
            assert src["citation"]
            assert src["filename"]

    def test_sources_include_parent_text(self, client: TestClient) -> None:
        r = client.post("/api/v1/search", json={"query": "back pain"})
        src = r.json()["sources"][0]
        # Parent-document retrieval: the generator gets more than the matched chunk.
        assert len(src["parent_text"]) >= len(src["text"])

    def test_doc_filter(self, client: TestClient) -> None:
        r = client.post(
            "/api/v1/search",
            json={"query": "pain", "doc_filter": ["backPain.pdf"]},
        )
        sources = r.json()["sources"]
        assert all(s["filename"] == "backPain.pdf" for s in sources)

    def test_top_n_respected(self, client: TestClient) -> None:
        r = client.post("/api/v1/search", json={"query": "pain", "top_n": 1})
        assert len(r.json()["sources"]) <= 1

    def test_empty_query_rejected(self, client: TestClient) -> None:
        assert client.post("/api/v1/search", json={"query": ""}).status_code == 422

    def test_missing_query_rejected(self, client: TestClient) -> None:
        assert client.post("/api/v1/search", json={}).status_code == 422

    def test_oversized_query_rejected(self, client: TestClient) -> None:
        r = client.post("/api/v1/search", json={"query": "x" * 3000})
        assert r.status_code == 422

    def test_invalid_top_k_rejected(self, client: TestClient) -> None:
        r = client.post("/api/v1/search", json={"query": "pain", "top_k": 0})
        assert r.status_code == 422


class TestReadiness:
    def test_ready_reports_component_status(self, client: TestClient) -> None:
        r = client.get("/api/v1/ready")
        assert r.status_code == 200
        body = r.json()
        assert body["qdrant"] is True
        assert body["indexed_chunks"] == 3
        # `ollama` may be False in CI; the field must still be present.
        assert "ollama" in body
