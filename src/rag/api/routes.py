from __future__ import annotations

import asyncio
import json
import logging
import urllib.request
from pathlib import Path
from typing import AsyncGenerator

from fastapi import APIRouter, File, HTTPException, UploadFile, status
from fastapi.responses import StreamingResponse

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
from rag.services.ingestion import IngestionService
from rag.services.query import QueryService

log = logging.getLogger("rag.api")
router = APIRouter()


@router.get("/health", response_model=HealthResponse, tags=["Sistema"])
def health_check() -> HealthResponse:
    c = get_container()
    pg_status = "desconocido"
    llm_status = "desconocido"

    # Verificar PostgreSQL
    try:
        import psycopg

        host = c.settings.get("PG_HOST", "localhost")
        port = int(c.settings.get("PG_PORT", "5432"))
        dbname = c.settings.get("PG_DATABASE", "rag")
        user = c.settings.get("PG_USER", "postgres")
        pwd = c.settings.get("PG_PASSWORD", "postgres")
        sslmode = c.settings.get("PG_SSLMODE", "disable")

        with psycopg.connect(
            f"host={host} port={port} dbname={dbname} user={user} password={pwd} sslmode={sslmode}",
            connect_timeout=2,
        ) as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT 1;")
                pg_status = "conectado"
    except Exception as exc:
        pg_status = f"error: {exc}"

    # Verificar LM Studio
    base_url = c.settings.get("OPENAI_BASE_URL", "http://localhost:1234/v1")
    try:
        req = urllib.request.Request(f"{base_url}/models", method="GET")
        with urllib.request.urlopen(req, timeout=2) as resp:
            if resp.status == 200:
                llm_status = "conectado"
    except Exception as exc:
        llm_status = f"error: {exc}"

    overall = "ok" if pg_status == "conectado" and llm_status == "conectado" else "degradado"
    return HealthResponse(
        status=overall,
        postgres=pg_status,
        llm_studio=llm_status,
        detalles={"embedding_model": c.embeddings.model_id, "llm_model": c.llm.model_id},
    )


@router.post("/api/v1/query", response_model=QueryResponse, tags=["RAG"])
def query_rag(body: QueryRequest) -> QueryResponse:
    c = get_container()
    svc = QueryService(c)
    try:
        result = svc.ask(body.pregunta.strip(), top_k=body.top_k)
        return QueryResponse(**result)
    except ProviderError as exc:
        log.error("Error del proveedor de IA: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"Error en el proveedor de IA: {exc}",
        )
    except Exception as exc:
        log.exception("Error interno procesando consulta")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(exc),
        )


@router.post("/api/v1/query/stream", tags=["RAG"])
async def query_rag_stream(body: QueryRequest):
    """Retorna la respuesta en tiempo real vía Server-Sent Events (SSE)."""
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

            # Enviar texto de la respuesta simulando o transmitiendo chunks
            full_text = result.get("respuesta", "")
            words = full_text.split(" ")
            for i, word in enumerate(words):
                chunk = word + (" " if i < len(words) - 1 else "")
                yield f"data: {json.dumps({'tipo': 'delta', 'contenido': chunk}, ensure_ascii=False)}\n\n"
                await asyncio.sleep(0.02)  # Pequeño retardo para visualización fluida en frontend

            yield f"data: {json.dumps({'tipo': 'fin'}, ensure_ascii=False)}\n\n"
        except Exception as exc:
            yield f"data: {json.dumps({'tipo': 'error', 'error': str(exc)}, ensure_ascii=False)}\n\n"

    return StreamingResponse(event_generator(), media_type="text/event-stream")


@router.get("/api/v1/documents", response_model=DocumentsResponse, tags=["Documentos"])
def list_documents() -> DocumentsResponse:
    c = get_container()
    docs: list[dict] = []
    total_chunks = 0

    # Si el proveedor es pgvector, consultar conteo agrupado por documento
    if c.settings.vector_provider == "pgvector":
        try:
            import psycopg

            host = c.settings.get("PG_HOST", "localhost")
            port = int(c.settings.get("PG_PORT", "5432"))
            dbname = c.settings.get("PG_DATABASE", "rag")
            user = c.settings.get("PG_USER", "postgres")
            pwd = c.settings.get("PG_PASSWORD", "postgres")
            sslmode = c.settings.get("PG_SSLMODE", "disable")

            with psycopg.connect(
                f"host={host} port={port} dbname={dbname} user={user} password={pwd} sslmode={sslmode}"
            ) as conn:
                with conn.cursor() as cur:
                    cur.execute(
                        """
                        SELECT COALESCE(metadata->>'source', 'desconocido') AS doc, COUNT(*) as cnt
                        FROM rag_vectors
                        WHERE index_name = %s
                        GROUP BY doc
                        ORDER BY doc ASC;
                        """,
                        (c.index_name,),
                    )
                    for r in cur.fetchall():
                        cnt = int(r[1])
                        total_chunks += cnt
                        docs.append({"archivo": r[0], "chunks": cnt})
        except Exception as exc:
            log.warning("No se pudo consultar rag_vectors directamente: %s", exc)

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


@router.post("/api/v1/ingest/upload", response_model=IngestUploadResponse, tags=["Documentos"])
async def upload_and_ingest(files: list[UploadFile] = File(...)) -> IngestUploadResponse:
    """Recibe archivos del frontend (PDF, Word, Markdown, TXT) y los indexa automáticamente."""
    c = get_container()
    svc = IngestionService(c)

    detalles: list[IngestUploadResult] = []
    errores: list[dict[str, str]] = []
    total_chunks = 0

    for file in files:
        ext = Path(file.filename).suffix.lower()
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
            c.objects.put(key, content)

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
            errores.append({"archivo": file.filename, "error": str(exc)})

    return IngestUploadResponse(
        archivos_procesados=len(detalles),
        total_chunks=total_chunks,
        detalles=detalles,
        errores=errores,
    )
