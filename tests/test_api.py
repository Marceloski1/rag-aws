from __future__ import annotations

import io
import pytest
from fastapi.testclient import TestClient

import tests.fakes  # noqa: F401
from rag.api.app import app
from rag.core.container import build_container, set_container
from rag.core.settings import Settings


@pytest.fixture(autouse=True)
def setup_fake_container(tmp_path):
    env = {
        "SECRETS_PROVIDER": "env",
        "OBJECT_PROVIDER": "local",
        "LOCAL_STORE_DIR": str(tmp_path),
        "EMBEDDING_PROVIDER": "fake",
        "LLM_PROVIDER": "fake",
        "VECTOR_PROVIDER": "memory",
        "CHUNK_SIZE": "200",
        "CHUNK_OVERLAP": "20",
    }
    c = build_container(Settings.from_env(env))
    set_container(c)
    return c


client = TestClient(app)


def test_health():
    resp = client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert "status" in data
    assert "postgres" in data
    assert "llm_studio" in data


def test_query_api(setup_fake_container):
    c = setup_fake_container
    c.objects.put("docs/test.txt", ("Información importante sobre la política de reembolsos. " * 10).encode())
    from rag.services.ingestion import IngestionService

    IngestionService(c).ingest_key("docs/test.txt")

    resp = client.post("/api/v1/query", json={"pregunta": "¿Cuál es la política?"})
    assert resp.status_code == 200
    data = resp.json()
    assert "respuesta" in data
    assert "fuentes" in data
    assert len(data["fuentes"]) > 0


def test_query_stream_api(setup_fake_container):
    resp = client.post("/api/v1/query/stream", json={"pregunta": "¿Hola?"})
    assert resp.status_code == 200
    assert "text/event-stream" in resp.headers["content-type"]
    text = resp.text
    assert "data:" in text


def test_upload_and_ingest(setup_fake_container):
    file_content = b"# Documento subido desde frontend\nContenido del manual."
    files = {"files": ("manual.md", io.BytesIO(file_content), "text/markdown")}
    resp = client.post("/api/v1/ingest/upload", files=files)
    assert resp.status_code == 200
    data = resp.json()
    assert data["archivos_procesados"] == 1
    assert data["total_chunks"] >= 1


def test_list_documents(setup_fake_container):
    c = setup_fake_container
    c.objects.put("docs/doc1.txt", b"Texto de prueba")
    resp = client.get("/api/v1/documents")
    assert resp.status_code == 200
    data = resp.json()
    assert data["total_documentos"] >= 1
