from __future__ import annotations

import hashlib
import json
import logging

from rag.core.container import Container
from rag.core.errors import ProviderError
from rag.core.models import VectorRecord
from rag.services.chunking import split_text
from rag.services.extraction import extract_text

log = logging.getLogger(__name__)


def doc_id_for(key: str) -> str:
    """ID corto y estable por documento (los IDs de Vectorize admiten máx. 64 bytes)."""
    return hashlib.sha1(key.encode("utf-8")).hexdigest()[:16]


def truncate_utf8(text: str, max_bytes: int) -> str:
    raw = text.encode("utf-8")
    return text if len(raw) <= max_bytes else raw[:max_bytes].decode("utf-8", "ignore")


def build_metadata(c: Container, source: str, doc_id: str, index: int, text: str) -> dict:
    meta = {"source": source, "doc_id": doc_id, "chunk_index": index}
    if c.settings.store_text_in_vector:
        meta["text"] = truncate_utf8(text, c.settings.max_text_bytes)
    return meta


def manifest_key(c: Container, doc_id: str) -> str:
    return f"{c.settings.chunks_prefix}{doc_id}.jsonl"


def read_manifest(c: Container, key: str) -> list[dict]:
    if not c.objects.exists(key):
        return []
    lines = c.objects.get(key).decode("utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def write_manifest(c: Container, key: str, rows: list[dict]) -> None:
    body = "\n".join(json.dumps(r, ensure_ascii=False) for r in rows).encode("utf-8")
    c.objects.put(key, body, "application/x-ndjson")


def embed_and_upsert(c: Container, rows: list[dict]) -> int:
    """Embebe y guarda filas de manifiesto [{id, source, doc_id, index, text}]. Devuelve nº de vectores."""
    batch_size = c.embeddings.max_batch_size
    total = 0
    for i in range(0, len(rows), batch_size):
        batch = rows[i:i + batch_size]
        vectors = c.embeddings.embed_documents([r["text"] for r in batch])
        if len(vectors) != len(batch) or any(len(v) != c.embeddings.dimensions for v in vectors):
            raise ProviderError("El proveedor devolvió embeddings incompletos o con dimensiones incorrectas")
        c.vectors.upsert([
            VectorRecord(r["id"], v, build_metadata(c, r["source"], r["doc_id"], r["index"], r["text"]))
            for r, v in zip(batch, vectors)
        ])
        total += len(batch)
    return total


class IngestionService:
    def __init__(self, container: Container):
        self.c = container

    def ingest_key(self, key: str) -> dict:
        s = self.c.settings
        data = self.c.objects.get(key)
        text = extract_text(key, data)
        doc_id = doc_id_for(key)
        pieces = split_text(text, s.chunk_size, s.chunk_overlap)

        rows = [{"id": f"{doc_id}-{i:05d}", "doc_id": doc_id, "index": i, "source": key, "text": piece}
                for i, piece in enumerate(pieces)]

        mkey = manifest_key(self.c, doc_id)
        previous_ids = {r["id"] for r in read_manifest(self.c, mkey)}

        self.c.vectors.ensure_index(self.c.embeddings.dimensions, s.metric)
        n = embed_and_upsert(self.c, rows)

        stale = list(previous_ids - {r["id"] for r in rows})
        if stale:
            self.c.vectors.delete(stale)
        # Preserve the previous IDs until every write and stale deletion succeeds.
        # A failed attempt can then be retried without losing the cleanup set.
        write_manifest(self.c, mkey, rows)

        log.info("ingest ok key=%s chunks=%d stale_deleted=%d index=%s",
                 key, n, len(stale), self.c.index_name)
        return {"key": key, "doc_id": doc_id, "chunks": n, "stale_deleted": len(stale)}

    def remove_key(self, key: str) -> dict:
        doc_id = doc_id_for(key)
        mkey = manifest_key(self.c, doc_id)
        ids = [r["id"] for r in read_manifest(self.c, mkey)]
        if ids:
            self.c.vectors.delete(ids)
        self.c.objects.delete(mkey)
        log.info("remove ok key=%s vectors=%d", key, len(ids))
        return {"key": key, "deleted": len(ids)}
