from __future__ import annotations

import re
from abc import ABC, abstractmethod
from typing import Any, Sequence

from .models import ChatMessage, GenerationResult, SearchHit, VectorRecord


def slug(value: str) -> str:
    """Minúsculas, solo [a-z0-9-]. Válido para nombres de índice en Vectorize y S3 Vectors."""
    return re.sub(r"[^a-z0-9]+", "-", value.lower()).strip("-")


class SecretsProvider(ABC):
    @abstractmethod
    def get_json(self, name: str) -> dict[str, Any]:
        """Devuelve un secreto JSON como diccionario."""


class ObjectStore(ABC):
    @abstractmethod
    def get(self, key: str) -> bytes: ...

    @abstractmethod
    def put(self, key: str, data: bytes, content_type: str = "application/octet-stream") -> None: ...

    @abstractmethod
    def delete(self, key: str) -> None: ...

    @abstractmethod
    def exists(self, key: str) -> bool: ...

    @abstractmethod
    def list_keys(self, prefix: str, start_after: str = "", limit: int = 1000) -> list[str]:
        """Claves ordenadas lexicográficamente, posteriores a `start_after`."""


class EmbeddingProvider(ABC):
    name: str  # identificador del provider ("cloudflare", "bedrock"...)
    model_id: str
    dimensions: int
    max_batch_size: int = 32

    @property
    def fingerprint(self) -> str:
        """Identifica de forma única el espacio vectorial. Dos fingerprints distintos NUNCA comparten índice."""
        return slug(f"{self.name}-{self.model_id}-{self.dimensions}")

    @abstractmethod
    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        """Embeddings de documentos (lote de a lo sumo `max_batch_size`)."""

    def embed_query(self, text: str) -> list[float]:
        """Por defecto igual que documentos; sobrescribir si el modelo distingue query/document."""
        return self.embed_documents([text])[0]


class LLMProvider(ABC):
    name: str
    model_id: str

    @abstractmethod
    def generate(
        self,
        messages: Sequence[ChatMessage],
        *,
        temperature: float = 0.2,
        max_tokens: int = 700,
    ) -> GenerationResult: ...


class VectorStore(ABC):
    name: str

    def __init__(self) -> None:
        self.index_name: str = ""

    def bind(self, index_name: str) -> "VectorStore":
        """Asocia el store a un índice concreto. Devuelve self para encadenar."""
        self.index_name = index_name
        return self

    @abstractmethod
    def ensure_index(self, dimensions: int, metric: str = "cosine") -> None:
        """Crea el índice si no existe; falla si existe con otras dimensiones."""

    @abstractmethod
    def upsert(self, records: Sequence[VectorRecord]) -> None: ...

    @abstractmethod
    def query(
        self,
        vector: Sequence[float],
        top_k: int,
        filter: dict[str, Any] | None = None,
    ) -> list[SearchHit]:
        """Devuelve hits ordenados de MAYOR a MENOR similitud (score normalizado)."""

    @abstractmethod
    def delete(self, ids: Sequence[str]) -> None: ...
