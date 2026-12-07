from __future__ import annotations

from typing import Sequence

from rag.core.interfaces import LLMProvider
from rag.core.errors import ProviderError
from rag.core.models import ChatMessage, GenerationResult
from rag.core.settings import Settings

from .client import CloudflareClient, get_client

DEFAULT_MODEL = "@cf/google/gemma-4-26b-a4b-it"


class CloudflareLLM(LLMProvider):
    name = "cloudflare"

    def __init__(self, client: CloudflareClient, model_id: str):
        self._client = client
        self.model_id = model_id

    @classmethod
    def from_settings(cls, settings: Settings, secrets) -> "CloudflareLLM":
        return cls(
            get_client(settings, secrets),
            settings.get("CF_LLM_MODEL", DEFAULT_MODEL),
        )

    def generate(self, messages: Sequence[ChatMessage], *, temperature: float = 0.2,
                 max_tokens: int = 700) -> GenerationResult:
        body = {
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            "temperature": temperature,
        }
        if self.model_id == DEFAULT_MODEL:
            body["max_completion_tokens"] = max_tokens
            body["chat_template_kwargs"] = {"enable_thinking": False}
        else:
            body["max_tokens"] = max_tokens
        result = self._client.request("POST", f"/ai/run/{self.model_id}", body)
        text = None
        if isinstance(result, dict):
            if "choices" in result:
                choices = result["choices"]
                if isinstance(choices, list) and choices and isinstance(choices[0], dict):
                    message = choices[0].get("message")
                    if isinstance(message, dict):
                        text = message.get("content")
            else:
                text = result.get("response")
        if not isinstance(text, str) or not text.strip():
            raise ProviderError("El proveedor de IA devolvió una respuesta vacía o inválida")
        return GenerationResult(text=text, usage=result.get("usage"))
