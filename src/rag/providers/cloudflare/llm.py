from __future__ import annotations

from typing import Sequence

from rag.core.interfaces import LLMProvider
from rag.core.models import ChatMessage, GenerationResult
from rag.core.settings import Settings

from .client import CloudflareClient, get_client


class CloudflareLLM(LLMProvider):
    name = "cloudflare"

    def __init__(self, client: CloudflareClient, model_id: str):
        self._client = client
        self.model_id = model_id

    @classmethod
    def from_settings(cls, settings: Settings, secrets) -> "CloudflareLLM":
        return cls(
            get_client(settings, secrets),
            settings.get("CF_LLM_MODEL", "@cf/meta/llama-3.3-70b-instruct-fp8-fast"),
        )

    def generate(self, messages: Sequence[ChatMessage], *, temperature: float = 0.2,
                 max_tokens: int = 700) -> GenerationResult:
        body = {
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        result = self._client.request("POST", f"/ai/run/{self.model_id}", body)
        return GenerationResult(text=result.get("response", ""), usage=result.get("usage"))
