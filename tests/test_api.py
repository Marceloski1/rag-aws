from __future__ import annotations

import io
from dataclasses import replace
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
    yield c
    set_container(None)


client = TestClient(app)


def test_health():
    resp = client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert "status" in data
    assert "postgres" in data
    assert "llm_studio" in data


def test_openapi_defines_api_key_authorization_for_swagger():
    schema = client.get("/openapi.json").json()
    scheme = schema.get("components", {}).get("securitySchemes", {}).get("RagApiKey", {})
    assert scheme.get("type") == "apiKey"
    assert scheme.get("in") == "header"
    assert scheme.get("name") == "x-api-key"


@pytest.mark.parametrize("path,method", [
    ("/api/v1/query", "post"),
    ("/api/v1/query/stream", "post"),
    ("/api/v1/documents", "get"),
    ("/api/v1/ingest/upload", "post"),
])
def test_private_operations_use_swagger_authorization_without_repeated_header(path, method):
    schema = client.get("/openapi.json").json()
    operation = schema["paths"][path][method]
    assert operation.get("security") == [{"RagApiKey": []}]
    assert not any(
        parameter.get("in") == "header" and parameter.get("name", "").lower() == "x-api-key"
        for parameter in operation.get("parameters", [])
    )


def test_health_remains_public_in_openapi():
    schema = client.get("/openapi.json").json()
    assert not schema.get("security")
    assert not schema["paths"]["/health"]["get"].get("security")


def test_swagger_ui_preserves_authorization_across_refresh():
    response = client.get("/docs")
    assert response.status_code == 200
    assert '"persistAuthorization": true' in response.text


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


def test_upload_openapi_exposes_required_multiple_binary_files():
    schema = client.get("/openapi.json").json()
    request = schema["paths"]["/api/v1/ingest/upload"]["post"]["requestBody"]
    assert request["required"] is True
    body = request["content"]["multipart/form-data"]["schema"]
    while "$ref" in body:
        reference = body["$ref"]
        body = schema
        for key in reference.removeprefix("#/").split("/"):
            body = body[key]
    assert "files" in body["required"]
    files = body["properties"]["files"]
    assert files["type"] == "array"
    assert files["items"]["type"] == "string"
    assert files["items"].get("format") == "binary"
    assert files["items"]["contentMediaType"] == "application/octet-stream"


def test_upload_accepts_and_indexes_two_real_pdf_files(setup_fake_container):
    from pypdf import PdfWriter
    from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

    def pdf_with_text(text):
        writer = PdfWriter()
        page = writer.add_blank_page(width=612, height=792)
        page[NameObject("/Resources")] = DictionaryObject({
            NameObject("/Font"): DictionaryObject({
                NameObject("/F1"): DictionaryObject({
                    NameObject("/Type"): NameObject("/Font"),
                    NameObject("/Subtype"): NameObject("/Type1"),
                    NameObject("/BaseFont"): NameObject("/Helvetica"),
                }),
            }),
        })
        content = DecodedStreamObject()
        content.set_data(f"BT /F1 12 Tf 50 700 Td ({text}) Tj ET".encode("ascii"))
        page.replace_contents(content)
        output = io.BytesIO()
        writer.write(output)
        return output.getvalue()

    first = pdf_with_text("Manual uno: garantia de doce meses.")
    second = pdf_with_text("Manual dos: reembolso durante treinta dias.")
    response = client.post("/api/v1/ingest/upload", files=[
        ("files", ("manual_uno.pdf", first, "application/pdf")),
        ("files", ("manual_dos.pdf", second, "application/pdf")),
    ])
    assert response.status_code == 200
    data = response.json()
    assert data["errores"] == []
    assert data["archivos_aceptados"] == data["archivos_procesados"] == 2
    assert {item["archivo"] for item in data["detalles"]} == {"docs/manual_uno.pdf", "docs/manual_dos.pdf"}
    assert all(item["chunks"] >= 1 for item in data["detalles"])
    assert setup_fake_container.objects.get("docs/manual_uno.pdf") == first
    assert setup_fake_container.objects.get("docs/manual_dos.pdf") == second


def test_list_documents(setup_fake_container):
    c = setup_fake_container
    c.objects.put("docs/doc1.txt", b"Texto de prueba")
    resp = client.get("/api/v1/documents")
    assert resp.status_code == 200
    data = resp.json()
    assert data["total_documentos"] >= 1


@pytest.mark.parametrize("method,path", [
    ("post", "/api/v1/query"),
    ("post", "/api/v1/query/stream"),
    ("get", "/api/v1/documents"),
    ("post", "/api/v1/ingest/upload"),
])
def test_private_routes_reject_missing_api_key(setup_fake_container, monkeypatch, method, path):
    c = setup_fake_container
    c.settings = replace(c.settings, env={"APP_SECRET_NAME": "rag/app"})
    monkeypatch.setenv("RAG_APP", '{"api_key":"test-private-key"}')
    resp = getattr(client, method)(path)
    assert resp.status_code == 401


def test_api_key_accepts_valid_key_and_rejects_wrong_key(setup_fake_container, monkeypatch):
    c = setup_fake_container
    c.settings = replace(c.settings, env={"APP_SECRET_NAME": "rag/app"})
    monkeypatch.setenv("RAG_APP", '{"api_key":"test-private-key"}')
    assert client.get("/api/v1/documents", headers={"x-api-key": "wrong"}).status_code == 401
    assert client.get("/api/v1/documents", headers={"x-api-key": "test-private-key"}).status_code == 200


def test_production_without_auth_configuration_fails_closed(setup_fake_container):
    c = setup_fake_container
    c.settings = replace(c.settings, app_env="production")
    assert client.get("/api/v1/documents").status_code == 503


def test_secret_failure_does_not_leak_details(setup_fake_container, monkeypatch):
    c = setup_fake_container
    c.settings = replace(c.settings, env={"APP_SECRET_NAME": "rag/app"})
    def unavailable(name):
        raise RuntimeError("password=do-not-expose")
    monkeypatch.setattr(c.secrets, "get_json", unavailable)
    resp = client.get("/api/v1/documents", headers={"x-api-key": "test"})
    assert resp.status_code == 503
    assert "do-not-expose" not in resp.text


def test_health_with_cloud_providers_does_not_call_localhost(setup_fake_container, monkeypatch):
    import rag.api.routes as routes
    c = setup_fake_container
    c.settings = replace(c.settings, llm_provider="cloudflare", embedding_provider="cloudflare")
    def forbidden(*args, **kwargs):
        pytest.fail("Cloud health must not contact LM Studio")
    monkeypatch.setattr(routes.urllib.request, "urlopen", forbidden)
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["llm_studio"] == "no_aplica"


def test_s3_upload_is_accepted_without_running_ingestion_twice(setup_fake_container, monkeypatch):
    c = setup_fake_container
    c.settings = replace(c.settings, object_provider="s3")
    from rag.services.ingestion import IngestionService
    def forbidden(*args, **kwargs):
        pytest.fail("S3 notification owns ingestion")
    monkeypatch.setattr(IngestionService, "ingest_key", forbidden)
    resp = client.post("/api/v1/ingest/upload", files={"files": ("manual.txt", b"contenido", "text/plain")})
    assert resp.status_code == 202
    assert resp.json()["archivos_procesados"] == 0
    assert resp.json()["archivos_aceptados"] == 1
    assert resp.json()["detalles"][0]["estado"] == "pendiente"
    assert c.objects.get("docs/manual.txt") == b"contenido"


def test_query_errors_do_not_expose_provider_credentials(setup_fake_container, monkeypatch):
    from rag.services.query import QueryService
    def fail(*args, **kwargs):
        raise RuntimeError("password=do-not-expose")
    monkeypatch.setattr(QueryService, "ask", fail)
    resp = client.post("/api/v1/query", json={"pregunta": "hola"})
    assert resp.status_code == 500
    assert "do-not-expose" not in resp.text


def test_cors_uses_origin_from_production_env_file(tmp_path, monkeypatch):
    import importlib
    import rag.api.app as app_module
    try:
        with monkeypatch.context() as patch:
            patch.chdir(tmp_path)
            patch.setenv("APP_ENV", "production")
            patch.delenv("ALLOWED_ORIGIN", raising=False)
            (tmp_path / ".env.production").write_text("ALLOWED_ORIGIN=https://frontend.example\n", encoding="utf-8")
            local_client = TestClient(importlib.reload(app_module).app)
            resp = local_client.get("/health", headers={"origin": "https://frontend.example"})
            assert resp.headers.get("access-control-allow-origin") == "https://frontend.example"
            other = local_client.get("/health", headers={"origin": "https://untrusted.example"})
            assert "access-control-allow-origin" not in other.headers
    finally:
        importlib.reload(app_module)


@pytest.mark.parametrize("origin", [None, "", "*"])
def test_production_cors_does_not_allow_unconfigured_or_wildcard_origin(tmp_path, monkeypatch, origin):
    import importlib
    import rag.api.app as app_module
    try:
        with monkeypatch.context() as patch:
            patch.chdir(tmp_path)
            patch.setenv("APP_ENV", "production")
            if origin is None:
                patch.delenv("ALLOWED_ORIGIN", raising=False)
            else:
                patch.setenv("ALLOWED_ORIGIN", origin)
            local_client = TestClient(importlib.reload(app_module).app)
            resp = local_client.get("/health", headers={"origin": "https://untrusted.example"})
            assert resp.status_code == 200
            assert "access-control-allow-origin" not in resp.headers
    finally:
        importlib.reload(app_module)


def test_development_cors_wildcard_does_not_advertise_credentials(tmp_path, monkeypatch):
    import importlib
    import rag.api.app as app_module
    try:
        with monkeypatch.context() as patch:
            patch.chdir(tmp_path)
            patch.setenv("APP_ENV", "development")
            patch.setenv("ALLOWED_ORIGIN", "*")
            local_client = TestClient(importlib.reload(app_module).app)
            resp = local_client.get("/health", headers={"origin": "http://localhost:3000"})
            assert resp.headers.get("access-control-allow-origin") == "*"
            assert "access-control-allow-credentials" not in resp.headers
    finally:
        importlib.reload(app_module)
