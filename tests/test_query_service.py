import tests.fakes  # noqa: F401  (registra los providers falsos)
import pytest
from rag.core.container import build_container
from rag.core.settings import Settings
from rag.services.ingestion import IngestionService
from rag.services.query import QueryService


def make(tmp_path):
    env = {
        "SECRETS_PROVIDER": "env", "OBJECT_PROVIDER": "local", "LOCAL_STORE_DIR": str(tmp_path),
        "EMBEDDING_PROVIDER": "fake", "LLM_PROVIDER": "fake", "VECTOR_PROVIDER": "memory",
        "CHUNK_SIZE": "200", "CHUNK_OVERLAP": "20",
    }
    return build_container(Settings.from_env(env))


def test_ingest_and_ask(tmp_path):
    c = make(tmp_path)
    c.objects.put("docs/a.txt", ("La garantía del producto es de doce meses. " * 20).encode("utf-8"))
    out = IngestionService(c).ingest_key("docs/a.txt")
    assert out["chunks"] > 1

    res = QueryService(c).ask("¿Cuánto dura la garantía?")
    assert res["fuentes"] and res["respuesta"].startswith("RESPUESTA_FALSA")


def test_reingest_removes_stale_chunks(tmp_path):
    c = make(tmp_path)
    svc = IngestionService(c)
    c.objects.put("docs/a.txt", ("x " * 1000).encode("utf-8"))
    svc.ingest_key("docs/a.txt")
    before = len(c.vectors.data)
    c.objects.put("docs/a.txt", ("x " * 100).encode("utf-8"))
    svc.ingest_key("docs/a.txt")
    assert len(c.vectors.data) < before


def test_index_name_includes_fingerprint(tmp_path):
    c = make(tmp_path)
    assert c.index_name == "docs-fake-hash-16"


@pytest.mark.parametrize("operation", ["upsert", "delete"])
def test_retry_after_failed_reingest_still_removes_stale_chunks(tmp_path, monkeypatch, operation):
    c = make(tmp_path)
    svc = IngestionService(c)
    c.objects.put("docs/a.txt", b"x " * 1000)
    svc.ingest_key("docs/a.txt")
    assert len(c.vectors.data) > 1
    c.objects.put("docs/a.txt", b"short document")
    original = getattr(c.vectors, operation)
    def fail_once(*args, **kwargs):
        monkeypatch.setattr(c.vectors, operation, original)
        raise RuntimeError("transient failure")
    monkeypatch.setattr(c.vectors, operation, fail_once)
    with pytest.raises(RuntimeError):
        svc.ingest_key("docs/a.txt")
    result = svc.ingest_key("docs/a.txt")
    assert result["chunks"] == 1
    assert len(c.vectors.data) == 1


def test_missing_embeddings_do_not_publish_an_incomplete_manifest(tmp_path, monkeypatch):
    from rag.core.errors import ProviderError
    c = make(tmp_path)
    c.objects.put("docs/a.txt", b"x " * 1000)
    monkeypatch.setattr(c.embeddings, "embed_documents", lambda texts: [])
    with pytest.raises(ProviderError):
        IngestionService(c).ingest_key("docs/a.txt")
    assert c.objects.list_keys("chunks/") == []
