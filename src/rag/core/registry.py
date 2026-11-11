from __future__ import annotations

import importlib
from typing import Any, Callable

from .errors import ConfigError
from .settings import Settings

# Providers incluidos. Formato: "modulo:Clase". Se importan SOLO cuando se usan (lazy).
BUILTIN: dict[str, dict[str, str]] = {
    "secrets": {
        "aws_secrets_manager": "rag.providers.aws.secrets:SecretsManagerSecrets",
        "env": "rag.providers.local:EnvSecrets",
    },
    "objects": {
        "s3": "rag.providers.aws.s3_objects:S3ObjectStore",
        "local": "rag.providers.local:LocalObjectStore",
    },
    "embedding": {
        "cloudflare": "rag.providers.cloudflare.embeddings:CloudflareEmbeddings",
        "bedrock": "rag.providers.aws.bedrock_embeddings:BedrockEmbeddings",
        "openai_compat": "rag.providers.openai_compat:OpenAICompatEmbeddings",
    },
    "llm": {
        "cloudflare": "rag.providers.cloudflare.llm:CloudflareLLM",
        "bedrock": "rag.providers.aws.bedrock_llm:BedrockLLM",
        "openai_compat": "rag.providers.openai_compat:OpenAICompatLLM",
    },
    "vector": {
        "vectorize": "rag.providers.cloudflare.vectorize:VectorizeStore",
        "s3vectors": "rag.providers.aws.s3_vectors:S3VectorsStore",
        "pgvector": "rag.providers.postgres_vector:PgVectorStore",
    },
}

# Providers registrados en runtime (tests, plugins propios).
_RUNTIME: dict[str, dict[str, Callable[..., Any]]] = {}


def register(kind: str, name: str):
    """Decorador para registrar un provider en runtime.

    La clase debe exponer `from_settings(settings, secrets)`.
    """

    def deco(cls):
        _RUNTIME.setdefault(kind, {})[name] = cls
        return cls

    return deco


def _resolve(kind: str, name: str):
    if name in _RUNTIME.get(kind, {}):
        return _RUNTIME[kind][name]
    path = BUILTIN.get(kind, {}).get(name)
    if path is None:
        available = sorted(set(BUILTIN.get(kind, {})) | set(_RUNTIME.get(kind, {})))
        raise ConfigError(f"Provider '{name}' no existe para '{kind}'. Disponibles: {available}")
    module_name, class_name = path.split(":")
    return getattr(importlib.import_module(module_name), class_name)


def create(kind: str, name: str, settings: Settings, secrets: Any = None):
    cls = _resolve(kind, name)
    return cls.from_settings(settings, secrets)
