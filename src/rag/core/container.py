from __future__ import annotations

import hashlib
from dataclasses import dataclass
from functools import lru_cache

from . import registry
from .interfaces import EmbeddingProvider, LLMProvider, ObjectStore, SecretsProvider, VectorStore, slug
from .settings import Settings


@dataclass
class Container:
    settings: Settings
    secrets: SecretsProvider
    objects: ObjectStore
    embeddings: EmbeddingProvider
    llm: LLMProvider
    vectors: VectorStore
    index_name: str


def derive_index_name(settings: Settings, embeddings: EmbeddingProvider) -> str:
    """Nombre estable y seguro. Incluye el fingerprint de embeddings para aislar espacios vectoriales."""
    if settings.index_name:
        return slug(settings.index_name)[:60]
    name = slug(f"{settings.index_prefix}-{embeddings.fingerprint}")
    if len(name) > 60:  # límites de Vectorize (64) y S3 Vectors (63)
        digest = hashlib.sha1(name.encode()).hexdigest()[:8]
        name = f"{name[:50]}-{digest}"
    return name


def build_container(settings: Settings | None = None) -> Container:
    settings = settings or Settings.from_env()
    secrets = registry.create("secrets", settings.secrets_provider, settings)
    objects = registry.create("objects", settings.object_provider, settings, secrets)
    embeddings = registry.create("embedding", settings.embedding_provider, settings, secrets)
    llm = registry.create("llm", settings.llm_provider, settings, secrets)
    vectors = registry.create("vector", settings.vector_provider, settings, secrets)
    index_name = derive_index_name(settings, embeddings)
    vectors.bind(index_name)
    return Container(settings, secrets, objects, embeddings, llm, vectors, index_name)


_OVERRIDE_CONTAINER: Container | None = None


def set_container(container: Container | None) -> None:
    global _OVERRIDE_CONTAINER
    _OVERRIDE_CONTAINER = container
    get_container.cache_clear()


@lru_cache(maxsize=1)
def get_container() -> Container:
    """Singleton por proceso/Lambda (se reutiliza en invocaciones 'warm')."""
    if _OVERRIDE_CONTAINER is not None:
        return _OVERRIDE_CONTAINER
    return build_container()
