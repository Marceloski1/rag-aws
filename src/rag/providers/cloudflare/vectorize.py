from __future__ import annotations

import json
from typing import Any, Sequence

from rag.core.errors import ConfigError, ProviderError
from rag.core.interfaces import VectorStore
from rag.core.models import SearchHit, VectorRecord
from rag.core.settings import Settings

from .client import CloudflareClient, get_client


class VectorizeStore(VectorStore):
    """Cloudflare Vectorize (API v2). Cosine: score alto = más similar (ya normalizado)."""

    name = "vectorize"
    UPSERT_BATCH = 500

    def __init__(self, client: CloudflareClient):
        super().__init__()
        self._client = client

    @classmethod
    def from_settings(cls, settings: Settings, secrets) -> "VectorizeStore":
        return cls(get_client(settings, secrets))

    def _path(self, suffix: str = "") -> str:
        return f"/vectorize/v2/indexes/{self.index_name}{suffix}"

    def ensure_index(self, dimensions: int, metric: str = "cosine") -> None:
        try:
            info = self._client.request("GET", self._path())
            existing = (info or {}).get("config", {}).get("dimensions")
            if existing and int(existing) != dimensions:
                raise ConfigError(
                    f"El índice '{self.index_name}' tiene {existing} dimensiones y el provider usa {dimensions}"
                )
        except ProviderError as exc:
            if exc.status != 404:
                raise
            self._client.request(
                "POST", "/vectorize/v2/indexes",
                {"name": self.index_name,
                 "description": "RAG index",
                 "config": {"dimensions": dimensions, "metric": metric}},
            )

    def upsert(self, records: Sequence[VectorRecord]) -> None:
        for i in range(0, len(records), self.UPSERT_BATCH):
            batch = records[i:i + self.UPSERT_BATCH]
            ndjson = "\n".join(
                json.dumps({"id": r.id, "values": r.values, "metadata": r.metadata}) for r in batch
            ).encode()
            self._client.request("POST", self._path("/upsert"), ndjson, "application/x-ndjson")

    def query(self, vector: Sequence[float], top_k: int,
              filter: dict[str, Any] | None = None) -> list[SearchHit]:
        body: dict[str, Any] = {"vector": list(vector), "topK": top_k, "returnMetadata": "all"}
        if filter:
            body["filter"] = filter
        result = self._client.request("POST", self._path("/query"), body)
        return [SearchHit(m["id"], float(m["score"]), m.get("metadata") or {})
                for m in (result or {}).get("matches", [])]

    def delete(self, ids: Sequence[str]) -> None:
        ids = list(ids)
        for i in range(0, len(ids), 500):
            self._client.request("POST", self._path("/delete_by_ids"), {"ids": ids[i:i + 500]})
