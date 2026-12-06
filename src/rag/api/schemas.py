from __future__ import annotations

from typing import Any
from pydantic import BaseModel, Field


class QueryRequest(BaseModel):
    pregunta: str = Field(..., min_length=1, max_length=2000, description="Pregunta a consultar en el RAG")
    top_k: int | None = Field(default=None, ge=1, le=20, description="Cantidad de fragmentos a recuperar")


class SourceItem(BaseModel):
    n: int
    fuente: str
    score: float


class QueryResponse(BaseModel):
    respuesta: str
    fuentes: list[SourceItem]
    timings: dict[str, int]


class DocumentItem(BaseModel):
    archivo: str
    chunks: int


class DocumentsResponse(BaseModel):
    total_documentos: int
    total_chunks: int
    documentos: list[DocumentItem]


class HealthResponse(BaseModel):
    status: str
    postgres: str
    llm_studio: str
    detalles: dict[str, Any] = {}


class IngestUploadResult(BaseModel):
    archivo: str
    chunks: int
    doc_id: str
    estado: str = "procesado"


class IngestUploadResponse(BaseModel):
    archivos_procesados: int
    archivos_aceptados: int = 0
    total_chunks: int
    detalles: list[IngestUploadResult]
    errores: list[dict[str, str]] = []
