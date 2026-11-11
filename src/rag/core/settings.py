from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping

DEFAULT_SYSTEM_PROMPT = (
    "Eres un asistente que responde SOLO con base en el contexto proporcionado. "
    "Si la respuesta no está en el contexto, di claramente que no la encuentras. "
    "Responde en el mismo idioma de la pregunta. "
    "Cuando uses información del contexto, cita el número del fragmento, por ejemplo [1]."
)


def _load_env_file(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    if not path.is_file():
        return values
    try:
        content = path.read_text(encoding="utf-8")
    except OSError:
        return values
    for line in content.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if "=" in line:
            key, val = line.split("=", 1)
            key = key.strip()
            val = val.strip()
            if (val.startswith('"') and val.endswith('"')) or (val.startswith("'") and val.endswith("'")):
                val = val[1:-1]
            values[key] = val
    return values


def _bool(value: str | None, default: bool) -> bool:
    if value is None or value == "":
        return default
    return value.strip().lower() in {"1", "true", "yes", "si", "sí"}


@dataclass(frozen=True)
class Settings:
    # Entorno
    app_env: str = "development"

    # Selección de providers
    secrets_provider: str = "aws_secrets_manager"
    object_provider: str = "s3"
    embedding_provider: str = "cloudflare"
    llm_provider: str = "cloudflare"
    vector_provider: str = "vectorize"

    # Almacenamiento
    docs_prefix: str = "docs/"
    chunks_prefix: str = "chunks/"

    # Índice
    index_prefix: str = "docs"
    index_name: str = ""
    metric: str = "cosine"

    # RAG
    chunk_size: int = 1000
    chunk_overlap: int = 150
    top_k: int = 5
    min_score: float = 0.0
    store_text_in_vector: bool = True
    max_text_bytes: int = 6000
    temperature: float = 0.2
    max_tokens: int = 700
    system_prompt: str = DEFAULT_SYSTEM_PROMPT

    # Entorno crudo para settings específicos de cada provider
    env: Mapping[str, str] = field(default_factory=dict, compare=False, hash=False, repr=False)

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> "Settings":
        if env is not None:
            e = dict(env)
        else:
            app_env = os.environ.get("APP_ENV", "development").lower()
            env_path = Path(f".env.{app_env}")
            if env_path.is_file():
                file_vars = _load_env_file(env_path)
            elif Path(".env.development").is_file():
                file_vars = _load_env_file(Path(".env.development"))
            else:
                file_vars = {}
            e = {**file_vars, **os.environ}

        return cls(
            app_env=e.get("APP_ENV", "development"),
            secrets_provider=e.get("SECRETS_PROVIDER", "aws_secrets_manager"),
            object_provider=e.get("OBJECT_PROVIDER", "s3"),
            embedding_provider=e.get("EMBEDDING_PROVIDER", "cloudflare"),
            llm_provider=e.get("LLM_PROVIDER", "cloudflare"),
            vector_provider=e.get("VECTOR_PROVIDER", "vectorize"),
            docs_prefix=e.get("DOCS_PREFIX", "docs/"),
            chunks_prefix=e.get("CHUNKS_PREFIX", "chunks/"),
            index_prefix=e.get("INDEX_PREFIX", "docs"),
            index_name=e.get("INDEX_NAME", ""),
            metric=e.get("VECTOR_METRIC", "cosine"),
            chunk_size=int(e.get("CHUNK_SIZE", "1000")),
            chunk_overlap=int(e.get("CHUNK_OVERLAP", "150")),
            top_k=int(e.get("TOP_K", "5")),
            min_score=float(e.get("MIN_SCORE", "0.0")),
            store_text_in_vector=_bool(e.get("STORE_TEXT_IN_VECTOR"), True),
            max_text_bytes=int(e.get("MAX_TEXT_BYTES", "6000")),
            temperature=float(e.get("LLM_TEMPERATURE", "0.2")),
            max_tokens=int(e.get("LLM_MAX_TOKENS", "700")),
            system_prompt=e.get("SYSTEM_PROMPT", DEFAULT_SYSTEM_PROMPT),
            env=e,
        )

    def get(self, key: str, default: str | None = None) -> str | None:
        value = self.env.get(key)
        return default if value in (None, "") else value

    def require(self, key: str) -> str:
        from .errors import ConfigError

        value = self.get(key)
        if value is None:
            raise ConfigError(f"Falta la variable de entorno obligatoria: {key}")
        return value
