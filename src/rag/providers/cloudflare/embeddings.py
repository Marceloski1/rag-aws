from __future__ import annotations

from typing import Sequence

from rag.core.interfaces import EmbeddingProvider
from rag.core.settings import Settings

from .client import CloudflareClient, get_client


class CloudflareEmbeddings(EmbeddingProvider):
    name = "cloudflare"
    max_batch_size = 50

    def __init__(self, client: CloudflareClient, model_id: str, dimensions: int):
        self._client = client
        self.model_id = model_id
        self.dimensions = dimensions

    @classmethod
    def from_settings(cls, settings: Settings, secrets) -> "CloudflareEmbeddings":
        return cls(
            get_client(settings, secrets),
            settings.get("CF_EMBED_MODEL", "@cf/baai/bge-m3"),
            int(settings.get("CF_EMBED_DIMENSIONS", "1024")),
        )

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        result = self._client.request("POST", f"/ai/run/{self.model_id}", {"text": list(texts)})
        vectors = result["data"]
        if len(vectors) != len(texts):
            raise ValueError("Cloudflare devolvió un número distinto de embeddings")
        return vectors
