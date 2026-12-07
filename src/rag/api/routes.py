from __future__ import annotations

import asyncio
import json
import hmac
import logging
import urllib.request
from pathlib import Path
from typing import AsyncGenerator

from fastapi import APIRouter, Depends, File, HTTPException, Response, Security, UploadFile, status
from fastapi.responses import StreamingResponse
from fastapi.security import APIKeyHeader

from rag.api.schemas import (
    DocumentsResponse,
    HealthResponse,
    IngestUploadResponse,
    IngestUploadResult,
    QueryRequest,
    QueryResponse,
)
from rag.core.container import get_container
from rag.core.errors import ProviderError
from rag.services.extraction import SUPPORTED_EXTENSIONS
from rag.services.ingestion import IngestionService, doc_id_for
from rag.services.query import QueryService

log = logging.getLogger("rag.api")
router = APIRouter()
api_key_header = APIKeyHeader(
    name="x-api-key",
    scheme_name="RagApiKey",
    description=(
        "Introduce la clave de la API una vez en Authorize. Swagger la envía en x-api-key "
        "y el navegador la recuerda al actualizar hasta pulsar Logout."
    ),
    auto_error=False,
)


def require_api_key(x_api_key: str | None = Security(api_key_header)) -> None:
    try:
        c = get_container()
        secret_name = c.settings.get("APP_SECRET_NAME")
        if not secret_name:
            if c.settings.app_env.lower() != "development":
                raise HTTPException(status_code=503, detail="Autenticación no configurada")
            return
        expected = c.secrets.get_json(secret_name).get("api_key")
        if not isinstance(expected, str) or not expected:
            raise HTTPException(status_code=503, detail="Autenticación no disponible")
    except HTTPException:
        raise
    except Exception as exc:
        log.error("No se pudo cargar la autenticación (%s)", type(exc).__name__)
        raise HTTPException(status_code=503, detail="Autenticación no disponible") from None
    if not x_api_key or not hmac.compare_digest(expected.encode(), x_api_key.encode()):
        raise HTTPException(status_code=401, detail="No autorizado")


@router.get("/health", response_model=HealthResponse, tags=["Sistema"])
def health_check() -> HealthResponse:
    try:
        c = get_container()
    except Exception as exc:
        log.error("Configuración de salud no disponible (%s)", type(exc).__name__)
        raise HTTPException(status_code=503, detail="Servicio no disponible") from None
    pg_status = "no_aplica"
    llm_status = "no_aplica"
    overall = "ok"
    if c.settings.vector_provider == "pgvector":
        try:
            c.vectors.check_health()
            pg_status = "conectado"
        except Exception as exc:
            log.error("Fallo de salud PostgreSQL (%s)", type(exc).__name__)
            pg_status = "error"
            overall = "degradado"
    if c.settings.llm_provider == "openai_compat":
        base_url = c.settings.get("OPENAI_BASE_URL", "http://localhost:1234/v1")
        headers = {}
        if key := c.settings.get("OPENAI_API_KEY"):
            headers["Authorization"] = f"Bearer {key}"
        try:
            req = urllib.request.Request(f"{base_url.rstrip('/')}/models", headers=headers, method="GET")
            with urllib.request.urlopen(req, timeout=2) as resp:
                llm_status = "conectado" if resp.status == 200 else "error"
        except Exception as exc:
            log.error("Fallo de salud LLM local (%s)", type(exc).__name__)
            llm_status = "error"
        if llm_status != "conectado":
            overall = "degradado"
    return HealthResponse(
        status=overall,
        postgres=pg_status,
        llm_studio=llm_status,
        detalles={
            "embedding_provider": c.settings.embedding_provider,
            "llm_provider": c.settings.llm_provider,
            "vector_provider": c.settings.vector_provider,
            "embedding_model": c.embeddings.model_id,
            "llm_model": c.llm.model_id,
            "cloud_connectivity": "no_comprobada",
        },
    )


@router.post("/api/v1/query", dependencies=[Depends(require_api_key)], response_model=QueryResponse, tags=["RAG"])
def query_rag(body: QueryRequest) -> QueryResponse:
    c = get_container()
    svc = QueryService(c)
    try:
        result = svc.ask(body.pregunta.strip(), top_k=body.top_k)
        return QueryResponse(**result)
    except ProviderError as exc:
        log.error("Error del proveedor de IA (%s)", type(exc).__name__)
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="El proveedor de IA no está disponible",
        )
    except Exception as exc:
        log.error("Error interno procesando consulta (%s)", type(exc).__name__)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Error interno",
        )


@router.post("/api/v1/query/stream", dependencies=[Depends(require_api_key)], tags=["RAG"])
async def query_rag_stream(body: QueryRequest):
    """Entrega por SSE la respuesta completa; no transmite tokens del proveedor."""
    c = get_container()
    svc = QueryService(c)

    async def event_generator() -> AsyncGenerator[str, None]:
        try:
            # Ejecutar consulta (en un thread para no bloquear el bucle de eventos)
            loop = asyncio.get_running_loop()
            result = await loop.run_in_executor(None, svc.ask, body.pregunta.strip(), body.top_k)

            # Enviar metadatos de fuentes primero
            sources_event = {
                "tipo": "fuentes",
                "fuentes": result.get("fuentes", []),
                "timings": result.get("timings", {}),
            }
            yield f"data: {json.dumps(sources_event, ensure_ascii=False)}\n\n"

            # La generación termina antes de repartir el texto en eventos SSE.
            full_text = result.get("respuesta", "")
            words = full_text.split(" ")
            for i, word in enumerate(words):
                chunk = word + (" " if i < len(words) - 1 else "")
                yield f"data: {json.dumps({'tipo': 'delta', 'contenido': chunk}, ensure_ascii=False)}\n\n"

            yield f"data: {json.dumps({'tipo': 'fin'}, ensure_ascii=False)}\n\n"
        except Exception as exc:
            log.error("Error de consulta SSE (%s)", type(exc).__name__)
            yield f"data: {json.dumps({'tipo': 'error', 'error': 'Error interno'}, ensure_ascii=False)}\n\n"

    return StreamingResponse(event_generator(), media_type="text/event-stream")


@router.get("/api/v1/documents", dependencies=[Depends(require_api_key)], response_model=DocumentsResponse, tags=["Documentos"])
def list_documents() -> DocumentsResponse:
    c = get_container()
    docs: list[dict] = []
    total_chunks = 0

    if c.settings.vector_provider == "pgvector":
        try:
            docs = c.vectors.list_documents()
            total_chunks = sum(d["chunks"] for d in docs)
        except Exception as exc:
            log.error("No se pudieron listar vectores (%s)", type(exc).__name__)
            raise HTTPException(status_code=503, detail="Documentos no disponibles") from None

    # Fallback al object store si la base de datos no arrojó resultados
    if not docs:
        keys = c.objects.list_keys(c.settings.docs_prefix)
        for k in keys:
            docs.append({"archivo": k, "chunks": 0})

    return DocumentsResponse(
        total_documentos=len(docs),
        total_chunks=total_chunks,
        documentos=docs,
    )


@router.post("/api/v1/ingest/upload", dependencies=[Depends(require_api_key)], response_model=IngestUploadResponse, tags=["Documentos"])
async def upload_and_ingest(
    response: Response,
    files: list[UploadFile] = File(
        ...,
        json_schema_extra={
            "items": {"type": "string", "format": "binary", "contentMediaType": "application/octet-stream"},
        },
    ),
) -> IngestUploadResponse:
    """Recibe archivos del frontend (PDF, Word, Markdown, TXT) y los indexa automáticamente."""
    c = get_container()
    svc = IngestionService(c)

    detalles: list[IngestUploadResult] = []
    errores: list[dict[str, str]] = []
    total_chunks = 0

    for file in files:
        ext = Path(file.filename or "").suffix.lower()
        if ext not in SUPPORTED_EXTENSIONS:
            errores.append(
                {
                    "archivo": file.filename,
                    "error": f"Extensión no permitida: {ext}. Formatos válidos: {sorted(SUPPORTED_EXTENSIONS)}",
                }
            )
            continue

        try:
            content = await file.read()
            key = f"{c.settings.docs_prefix}{Path(file.filename).name}"
            await asyncio.to_thread(c.objects.put, key, content)
            if c.settings.object_provider == "s3":
                detalles.append(IngestUploadResult(
                    archivo=key, chunks=0, doc_id=doc_id_for(key), estado="pendiente",
                ))
                response.status_code = status.HTTP_202_ACCEPTED
                continue

            loop = asyncio.get_running_loop()
            res = await loop.run_in_executor(None, svc.ingest_key, key)

            chunks = res.get("chunks", 0)
            total_chunks += chunks
            detalles.append(
                IngestUploadResult(
                    archivo=key,
                    chunks=chunks,
                    doc_id=res.get("doc_id", ""),
                )
            )
        except Exception as exc:
            log.error("Fallo de ingesta (%s)", type(exc).__name__)
            errores.append({"archivo": file.filename, "error": "No se pudo procesar el archivo"})

    return IngestUploadResponse(
        archivos_procesados=sum(d.estado == "procesado" for d in detalles),
        archivos_aceptados=len(detalles),
        total_chunks=total_chunks,
        detalles=detalles,
        errores=errores,
    )
