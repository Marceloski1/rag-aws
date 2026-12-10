from __future__ import annotations

import json
from typing import Any

import boto3

from rag.core.interfaces import SecretsProvider
from rag.core.settings import Settings


class SecretsManagerSecrets(SecretsProvider):
    def __init__(self, region: str | None = None):
        self._client = boto3.client("secretsmanager", region_name=region)
        self._cache: dict[str, dict[str, Any]] = {}

    @classmethod
    def from_settings(cls, settings: Settings, secrets=None) -> "SecretsManagerSecrets":
        return cls(settings.get("AWS_REGION"))

    def get_json(self, name: str) -> dict[str, Any]:
        if name not in self._cache:
            value = self._client.get_secret_value(SecretId=name)["SecretString"]
            try:
                parsed = json.loads(value)
            except ValueError:
                parsed = value
            if isinstance(parsed, str):
                text = parsed.strip()
                if text.lower().startswith("database_url="):
                    text = text.split("=", 1)[1].strip()
                self._cache[name] = {"database_url": text}
            elif isinstance(parsed, dict):
                self._cache[name] = parsed
            else:
                raise ValueError("El secreto no contiene un objeto JSON")
        return self._cache[name]
