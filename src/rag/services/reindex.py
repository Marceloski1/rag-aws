from __future__ import annotations

import logging
import time
from typing import Callable

from rag.core.container import Container
from rag.services.ingestion import embed_and_upsert, read_manifest

log = logging.getLogger(__name__)


class ReindexService:
    """Reconstruye el índice activo a partir de los manifiestos de chunks en S3."""

    def __init__(self, container: Container):
        self.c = container

    def run(self, start_after: str = "", limit: int = 200,
            time_left_ms: Callable[[], int] | None = None, reserve_ms: int = 60_000) -> dict:
        self.c.vectors.ensure_index(self.c.embeddings.dimensions, self.c.settings.metric)
        keys = self.c.objects.list_keys(self.c.settings.chunks_prefix, start_after, limit)
        processed, vectors, last = 0, 0, start_after
        for key in keys:
            if time_left_ms and time_left_ms() < reserve_ms:
                break
            rows = read_manifest(self.c, key)
            vectors += embed_and_upsert(self.c, rows)
            processed += 1
            last = key
        done = processed == len(keys) and len(keys) < limit
        log.info("reindex lote docs=%d vectors=%d index=%s done=%s",
                 processed, vectors, self.c.index_name, done)
        return {"processed": processed, "vectors": vectors,
                "next": None if done else last, "index": self.c.index_name}
