from __future__ import annotations

import hashlib
import math

from rag.core.interfaces import EmbeddingProvider, LLMProvider, VectorStore
from rag.core.models import GenerationResult, SearchHit, VectorRecord
from rag.core.registry import register


@register("embedding", "fake")
class FakeEmbeddings(EmbeddingProvider):
    name, model_id, dimensions = "fake", "hash", 16

    @classmethod
    def from_settings(cls, settings, secrets=None):
        return cls()

    def embed_documents(self, texts):
        out = []
        for t in texts:
            h = hashlib.sha256(t.lower().encode()).digest()
            v = [b / 255 for b in h[:16]]
            n = math.sqrt(sum(x * x for x in v))
            out.append([x / n for x in v])
        return out


@register("llm", "fake")
class FakeLLM(LLMProvider):
    name, model_id = "fake", "echo"

    @classmethod
    def from_settings(cls, settings, secrets=None):
        return cls()

    def generate(self, messages, *, temperature=0.2, max_tokens=700):
        return GenerationResult(text="RESPUESTA_FALSA: " + messages[-1].content[:40])


@register("vector", "memory")
class MemoryStore(VectorStore):
    name = "memory"

    def __init__(self):
        super().__init__()
        self.data: dict[str, VectorRecord] = {}

    @classmethod
    def from_settings(cls, settings, secrets=None):
        return cls()

    def ensure_index(self, dimensions, metric="cosine"):
        pass

    def upsert(self, records):
        for r in records:
            self.data[r.id] = r

    def query(self, vector, top_k, filter=None):
        def cos(a, b):
            return sum(x * y for x, y in zip(a, b))
        hits = [SearchHit(r.id, cos(vector, r.values), r.metadata) for r in self.data.values()]
        return sorted(hits, key=lambda h: h.score, reverse=True)[:top_k]

    def delete(self, ids):
        for i in ids:
            self.data.pop(i, None)
