from __future__ import annotations

from typing import Sequence

import boto3

from rag.core.errors import ProviderError
from rag.core.interfaces import LLMProvider
from rag.core.models import ChatMessage, GenerationResult
from rag.core.settings import Settings


class BedrockLLM(LLMProvider):
    name = "bedrock"

    def __init__(self, model_id: str, region: str | None = None):
        self.model_id = model_id
        self._rt = boto3.client("bedrock-runtime", region_name=region)

    @classmethod
    def from_settings(cls, settings: Settings, secrets=None) -> "BedrockLLM":
        return cls(settings.get("BEDROCK_LLM_MODEL_ID", "amazon.nova-lite-v1:0"),
                   settings.get("AWS_REGION"))

    def generate(self, messages: Sequence[ChatMessage], *, temperature: float = 0.2,
                 max_tokens: int = 700) -> GenerationResult:
        system = [{"text": m.content} for m in messages if m.role == "system"]
        convo = [
            {"role": m.role, "content": [{"text": m.content}]}
            for m in messages if m.role in ("user", "assistant")
        ]
        kwargs = {
            "modelId": self.model_id,
            "messages": convo,
            "inferenceConfig": {"temperature": temperature, "maxTokens": max_tokens},
        }
        if system:
            kwargs["system"] = system
        try:
            resp = self._rt.converse(**kwargs)
        except Exception as exc:
            code = getattr(exc, "response", {}).get("Error", {}).get("Code", "")
            raise ProviderError(f"Bedrock Converse: {exc}",
                                retryable=code in {"ThrottlingException", "ServiceUnavailableException"}) from exc
        blocks = resp["output"]["message"]["content"]
        text = "".join(b.get("text", "") for b in blocks)
        return GenerationResult(text=text, usage=resp.get("usage"))
