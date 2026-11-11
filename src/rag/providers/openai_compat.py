from __future__ import annotations

import json
import urllib.error
import urllib.request
from typing import Any, Sequence

from rag.core.errors import ProviderError
from rag.core.interfaces import EmbeddingProvider, LLMProvider
from rag.core.models import ChatMessage, GenerationResult
from rag.core.settings import Settings


def _post_json(url: str, data: dict[str, Any], api_key: str = "", timeout: float = 60.0) -> dict[str, Any]:
    body = json.dumps(data).encode("utf-8")
    headers = {
        "Content-Type": "application/json",
        "Accept": "application/json",
    }
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    req = urllib.request.Request(url, data=body, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            content = resp.read().decode("utf-8")
            return json.loads(content)
    except urllib.error.HTTPError as exc:
        err_body = exc.read().decode("utf-8", errors="replace")
        raise ProviderError(f"OpenAI compat HTTP error {exc.code}: {err_body}", status=exc.code) from exc
    except urllib.error.URLError as exc:
        raise ProviderError(f"OpenAI compat connection error: {exc.reason}", retryable=True) from exc


class OpenAICompatEmbeddings(EmbeddingProvider):
    name = "openai_compat"
    max_batch_size = 32

    def __init__(
        self,
        base_url: str = "http://localhost:1234/v1",
        api_key: str = "",
        model_id: str = "gpustack/bge-m3-GGUF",
        dimensions: int = 1024,
    ):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model_id = model_id
        self.dimensions = dimensions

    @classmethod
    def from_settings(cls, settings: Settings, secrets=None) -> "OpenAICompatEmbeddings":
        return cls(
            base_url=settings.get("OPENAI_BASE_URL", "http://localhost:1234/v1") or "http://localhost:1234/v1",
            api_key=settings.get("OPENAI_API_KEY", "") or "",
            model_id=settings.get("EMBEDDING_MODEL_ID", "gpustack/bge-m3-GGUF") or "gpustack/bge-m3-GGUF",
            dimensions=int(settings.get("EMBEDDING_DIMENSIONS", "1024") or "1024"),
        )

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        url = f"{self.base_url}/embeddings"
        payload = {
            "model": self.model_id,
            "input": list(texts),
        }
        res = _post_json(url, payload, api_key=self.api_key)
        data = res.get("data", [])
        sorted_data = sorted(data, key=lambda item: item.get("index", 0))
        return [item["embedding"] for item in sorted_data]


class OpenAICompatLLM(LLMProvider):
    name = "openai_compat"

    def __init__(
        self,
        base_url: str = "http://localhost:1234/v1",
        api_key: str = "",
        model_id: str = "LFM2-2.6B-Exp",
    ):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model_id = model_id

    @classmethod
    def from_settings(cls, settings: Settings, secrets=None) -> "OpenAICompatLLM":
        return cls(
            base_url=settings.get("OPENAI_BASE_URL", "http://localhost:1234/v1") or "http://localhost:1234/v1",
            api_key=settings.get("OPENAI_API_KEY", "") or "",
            model_id=settings.get("LLM_MODEL_ID", "LFM2-2.6B-Exp") or "LFM2-2.6B-Exp",
        )

    def generate(
        self,
        messages: Sequence[ChatMessage],
        *,
        temperature: float = 0.2,
        max_tokens: int = 700,
    ) -> GenerationResult:
        url = f"{self.base_url}/chat/completions"
        payload = {
            "model": self.model_id,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        res = _post_json(url, payload, api_key=self.api_key)
        choices = res.get("choices", [])
        text = ""
        if choices:
            message = choices[0].get("message", {})
            text = message.get("content", "") or ""
        usage = res.get("usage")
        return GenerationResult(text=text, usage=usage)
