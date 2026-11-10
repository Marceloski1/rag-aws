from __future__ import annotations

import logging
import time

from rag.core.container import Container
from rag.core.models import ChatMessage

log = logging.getLogger(__name__)

NO_INFO = "No encontré información relevante en los documentos para responder esa pregunta."


class QueryService:
    def __init__(self, container: Container):
        self.c = container

    def ask(self, question: str, top_k: int | None = None) -> dict:
        s = self.c.settings
        timings: dict[str, int] = {}

        t = time.perf_counter()
        qvec = self.c.embeddings.embed_query(question)
        timings["embed_ms"] = int((time.perf_counter() - t) * 1000)

        t = time.perf_counter()
        hits = self.c.vectors.query(qvec, top_k or s.top_k)
        timings["search_ms"] = int((time.perf_counter() - t) * 1000)

        hits = [h for h in hits if h.score >= s.min_score and h.text]
        if not hits:
            return {"respuesta": NO_INFO, "fuentes": [], "timings": timings}

        context = "\n\n".join(f"[{i}] (fuente: {h.source})\n{h.text}" for i, h in enumerate(hits, 1))
        messages = [
            ChatMessage("system", s.system_prompt),
            ChatMessage("user", f"Contexto:\n{context}\n\nPregunta: {question}"),
        ]

        t = time.perf_counter()
        result = self.c.llm.generate(messages, temperature=s.temperature, max_tokens=s.max_tokens)
        timings["llm_ms"] = int((time.perf_counter() - t) * 1000)

        log.info("query ok hits=%d timings=%s providers=%s/%s/%s", len(hits), timings,
                 self.c.embeddings.name, self.c.vectors.name, self.c.llm.name)
        return {
            "respuesta": result.text,
            "fuentes": [{"n": i, "fuente": h.source, "score": round(h.score, 4)}
                        for i, h in enumerate(hits, 1)],
            "timings": timings,
        }
