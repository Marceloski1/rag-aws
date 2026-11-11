from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from rag.core.errors import ConfigError
from rag.core.interfaces import ObjectStore, SecretsProvider
from rag.core.settings import Settings


class EnvSecrets(SecretsProvider):
    """Lee secretos desde variables de entorno: el secreto 'rag/cloudflare' -> RAG_CLOUDFLARE (JSON)."""

    @classmethod
    def from_settings(cls, settings: Settings, secrets=None) -> "EnvSecrets":
        return cls()

    def get_json(self, name: str) -> dict[str, Any]:
        var = name.upper().replace("/", "_").replace("-", "_")
        raw = os.environ.get(var)
        if not raw:
            raise ConfigError(f"Define la variable {var} con el JSON del secreto '{name}'")
        return json.loads(raw)


class LocalObjectStore(ObjectStore):
    def __init__(self, root: str):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    @classmethod
    def from_settings(cls, settings: Settings, secrets=None) -> "LocalObjectStore":
        return cls(settings.get("LOCAL_STORE_DIR", "./.local-store"))

    def _p(self, key: str) -> Path:
        return self.root / key

    def get(self, key: str) -> bytes:
        return self._p(key).read_bytes()

    def put(self, key: str, data: bytes, content_type: str = "application/octet-stream") -> None:
        p = self._p(key)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)

    def delete(self, key: str) -> None:
        self._p(key).unlink(missing_ok=True)

    def exists(self, key: str) -> bool:
        return self._p(key).exists()

    def list_keys(self, prefix: str, start_after: str = "", limit: int = 1000) -> list[str]:
        keys = sorted(
            str(p.relative_to(self.root)).replace("\\", "/")
            for p in self.root.rglob("*")
            if p.is_file()
        )
        return [k for k in keys if k.startswith(prefix) and k > start_after][:limit]
