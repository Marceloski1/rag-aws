from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from typing import Sequence

import boto3

from rag.core.errors import ConfigError, ProviderError
from rag.core.interfaces import EmbeddingProvider
from rag.core.settings import Settings


class BedrockEmbeddings(EmbeddingProvider):
    name = "bedrock"

    def __init__(self, model_id: str, dimensions: int, region: str | None = None):
        self.model_id = model_id
        self.dimensions = dimensions
        self._rt = boto3.client("bedrock-runtime", region_name=region)
        if model_id.startswith("amazon.titan-embed"):
            self._family = "titan"
            self.max_batch_size = 16
        elif model_id.startswith("cohere.embed"):
            self._family = "cohere"
            self.max_batch_size = 96
        else:
            raise ConfigError(f"Familia de embeddings Bedrock no soportada: {model_id}")

    @classmethod
    def from_settings(cls, settings: Settings, secrets=None) -> "BedrockEmbeddings":
        return cls(
            settings.get("BEDROCK_EMBED_MODEL_ID", "amazon.titan-embed-text-v2:0"),
            int(settings.get("BEDROCK_EMBED_DIMENSIONS", "1024")),
            settings.get("AWS_REGION"),
        )

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return self._embed(list(texts), "search_document")

    def embed_query(self, text: str) -> list[float]:
        return self._embed([text], "search_query")[0]

    def _embed(self, texts: list[str], input_type: str) -> list[list[float]]:
        if not texts:
            return []
        if self._family == "titan":
            with ThreadPoolExecutor(max_workers=8) as pool:
                return list(pool.map(self._titan_one, texts))
        return self._cohere(texts, input_type)

    def _invoke(self, body: dict) -> dict:
        try:
            resp = self._rt.invoke_model(modelId=self.model_id, body=json.dumps(body),
                                         contentType="application/json", accept="application/json")
            return json.loads(resp["body"].read())
        except Exception as exc:
            code = getattr(exc, "response", {}).get("Error", {}).get("Code", "")
            raise ProviderError(f"Bedrock embeddings: {exc}",
                                retryable=code in {"ThrottlingException", "ServiceUnavailableException"}) from exc

    def _titan_one(self, text: str) -> list[float]:
        out = self._invoke({"inputText": text, "dimensions": self.dimensions, "normalize": True})
        return out["embedding"]

    def _cohere(self, texts: list[str], input_type: str) -> list[list[float]]:
        out = self._invoke({"texts": texts, "input_type": input_type, "truncate": "END"})
        return out["embeddings"]
