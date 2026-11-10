# RAG híbrido: IA en Cloudflare, todo lo demás en AWS, con arquitectura de *providers*

> **Objetivo:** construir un RAG (Retrieval-Augmented Generation) donde **solo los servicios de IA** (embeddings, LLM y base vectorial) viven en Cloudflare, y **todo lo demás** (almacenamiento, API, secretos, logs) vive en AWS. Cada pieza de IA se accede mediante una **interfaz (provider)**, de modo que cuando AWS te habilite Amazon Bedrock puedas migrar **cambiando variables de entorno**, sin reescribir la lógica de negocio.

---

## Tabla de contenido

1. [Resumen ejecutivo](#1-resumen-ejecutivo)
2. [Principios de diseño](#2-principios-de-diseño)
3. [Arquitectura](#3-arquitectura)
4. [Mapa de providers (puertos y adaptadores)](#4-mapa-de-providers-puertos-y-adaptadores)
5. [Estructura del repositorio](#5-estructura-del-repositorio)
6. [Prerrequisitos](#6-prerrequisitos)
7. [Configuración (variables de entorno y secretos)](#7-configuración-variables-de-entorno-y-secretos)
8. [Código: núcleo (`core`)](#8-código-núcleo-core)
9. [Código: providers de Cloudflare](#9-código-providers-de-cloudflare)
10. [Código: providers de AWS (incluye Bedrock, listos para el cambio)](#10-código-providers-de-aws-incluye-bedrock-listos-para-el-cambio)
11. [Código: servicios de negocio](#11-código-servicios-de-negocio)
12. [Código: handlers de Lambda y CLI local](#12-código-handlers-de-lambda-y-cli-local)
13. [Infraestructura como código (AWS SAM)](#13-infraestructura-como-código-aws-sam)
14. [Setup paso a paso de Cloudflare](#14-setup-paso-a-paso-de-cloudflare)
15. [Despliegue paso a paso en AWS](#15-despliegue-paso-a-paso-en-aws)
16. [Pruebas](#16-pruebas)
17. [Migración a Amazon Bedrock (runbook)](#17-migración-a-amazon-bedrock-runbook)
18. [Cómo agregar un provider nuevo](#18-cómo-agregar-un-provider-nuevo)
19. [Seguridad](#19-seguridad)
20. [Observabilidad, costos y límites](#20-observabilidad-costos-y-límites)
21. [Troubleshooting](#21-troubleshooting)
22. [Checklist final y roadmap](#22-checklist-final-y-roadmap)

---

## 1. Resumen ejecutivo

| Capa | Hoy (sin tokens AWS) | Mañana (con Bedrock) | Cambio necesario |
|---|---|---|---|
| Embeddings | Cloudflare Workers AI (`bge-m3`) | Bedrock Titan Text Embeddings v2 / Cohere Embed | `EMBEDDING_PROVIDER=bedrock` + **reindexar** |
| LLM | Cloudflare Workers AI (Llama) | Bedrock (Nova, Claude, etc.) vía Converse API | `LLM_PROVIDER=bedrock` (sin reindexar) |
| Base vectorial | Cloudflare Vectorize | Amazon S3 Vectors (u otra) | `VECTOR_PROVIDER=s3vectors` + **reindexar** |
| Documentos | S3 | S3 | nada |
| API / orquestación | Lambda + API Gateway | Lambda + API Gateway | nada |
| Secretos | Secrets Manager | Secrets Manager (o IAM para Bedrock) | nada |
| Logs | CloudWatch | CloudWatch | nada |

**Idea clave:** el texto fuente y los *chunks* viven en S3 (fuente de verdad). Los vectores son un **derivado reconstruible**. Por eso cambiar de proveedor de embeddings o de base vectorial se reduce a ejecutar un *reindex* desde los chunks guardados en S3, sin volver a procesar los documentos originales.

---

## 2. Principios de diseño

1. **Puertos y adaptadores (arquitectura hexagonal).** La lógica de negocio (ingesta y consulta) solo conoce *interfaces abstractas*: `EmbeddingProvider`, `LLMProvider`, `VectorStore`, `ObjectStore`, `SecretsProvider`. Nunca importa Cloudflare ni boto3 directamente.
2. **Selección por configuración.** Cada provider se elige con una variable de entorno (`EMBEDDING_PROVIDER=cloudflare`). No hay `if provider == ...` en la lógica de negocio.
3. **Registro extensible.** Un registro (`registry`) resuelve `(tipo, nombre)` → clase. Agregar un provider = escribir una clase y una línea en el registro (o usar el decorador `@register`).
4. **Carga perezosa (lazy).** Los módulos de cada provider se importan solo cuando se usan. Una Lambda configurada con Cloudflare no carga código de Bedrock y viceversa.
5. **Sin dependencias pesadas.** Los providers de Cloudflare usan solo la librería estándar (`urllib`). `boto3` ya viene en el runtime de Lambda. Cero capas obligatorias (excepto `pypdf` si procesas PDFs).
6. **Los vectores son desechables.** Los chunks se guardan en S3 en formato JSONL, independientes de cualquier proveedor. Reindexar es una operación normal, no una emergencia.
7. **Aislamiento por *fingerprint* de embeddings.** El nombre del índice incluye proveedor, modelo y dimensiones (`docs-cloudflare-cf-baai-bge-m3-1024`). Así **nunca** se mezclan vectores de modelos distintos en el mismo índice (error silencioso muy común).
8. **Semántica de scores normalizada.** Todos los `VectorStore` devuelven `score` donde **mayor = más similar**, aunque el backend devuelva distancias.
9. **Idempotencia.** Reingestar el mismo documento reemplaza sus vectores y elimina los que sobran.
10. **Fakes para pruebas.** Al ser todo interfaces, puedes probar la lógica completa sin red, con providers falsos en memoria.

---

## 3. Arquitectura

### 3.1 Vista general

```mermaid
flowchart LR
    subgraph AWS
        U[Usuario / Frontend] -->|POST /query| APIGW[API Gateway HTTP API]
        APIGW --> QL[Lambda consulta]
        S3D[(S3 docs/)] -->|ObjectCreated / ObjectRemoved| IL[Lambda ingesta]
        IL --> S3C[(S3 chunks/ JSONL)]
        RL[Lambda reindex] --> S3C
        SM[Secrets Manager]
        CW[CloudWatch Logs]
    end

    subgraph "Capa de IA (intercambiable por providers)"
        EMB[EmbeddingProvider]
        LLM[LLMProvider]
        VEC[VectorStore]
    end

    subgraph Cloudflare
        WAI[Workers AI: embeddings + LLM]
        VZ[Vectorize]
    end

    subgraph "AWS (futuro)"
        BR[Bedrock: Titan / Nova / Claude]
        S3V[S3 Vectors]
    end

    IL --> EMB
    IL --> VEC
    QL --> EMB
    QL --> VEC
    QL --> LLM
    RL --> EMB
    RL --> VEC

    EMB -.->|hoy| WAI
    LLM -.->|hoy| WAI
    VEC -.->|hoy| VZ
    EMB -.->|después| BR
    LLM -.->|después| BR
    VEC -.->|después| S3V

    IL --> SM
    QL --> SM
```

### 3.2 Flujo de ingesta

1. Subes un archivo a `s3://<bucket>/docs/...`.
2. S3 dispara la Lambda `ingesta` (solo para el prefijo `docs/`).
3. La Lambda lee el archivo, **extrae el texto**, lo **divide en chunks**.
4. Escribe los chunks en `s3://<bucket>/chunks/<doc_id>.jsonl` (fuente de verdad).
5. Genera embeddings por lotes con el `EmbeddingProvider` activo.
6. Hace `upsert` en el `VectorStore` activo.
7. Elimina los vectores antiguos del mismo documento que ya no existan.

### 3.3 Flujo de consulta

1. El frontend hace `POST /query` con `{"pregunta": "..."}`.
2. La Lambda `consulta` valida la entrada y (opcional) la API key.
3. `EmbeddingProvider.embed_query(pregunta)`.
4. `VectorStore.query(vector, top_k)`.
5. Se arma el prompt con los fragmentos numerados `[1]`, `[2]`...
6. `LLMProvider.generate(messages)`.
7. Respuesta JSON: `respuesta`, `fuentes`, `timings`.

### 3.4 Flujo de reindexado (migración)

1. Cambias las variables de entorno de la Lambda `reindex` (o una copia) al nuevo provider.
2. La Lambda recorre `chunks/*.jsonl`, re-embebe y hace upsert en el **nuevo índice** (nombre distinto por el fingerprint).
3. Validas calidad con un set de preguntas de referencia.
4. Cambias las variables de la Lambda `consulta`. Rollback = volver a las variables anteriores.

---

## 4. Mapa de providers (puertos y adaptadores)

| Puerto (interfaz) | Responsabilidad | Adaptadores incluidos | Adaptadores futuros posibles |
|---|---|---|---|
| `SecretsProvider` | Leer secretos JSON | `aws_secrets_manager`, `env` | SSM Parameter Store, Vault |
| `ObjectStore` | Leer/escribir/listar objetos (docs y chunks) | `s3`, `local` | GCS, Azure Blob, R2 |
| `EmbeddingProvider` | Texto → vector | `cloudflare` (bge-m3), `bedrock` (Titan v2, Cohere) | OpenAI, Voyage, Ollama |
| `LLMProvider` | Mensajes → respuesta | `cloudflare` (Llama), `bedrock` (Converse API) | OpenAI-compatible, Anthropic directo, Ollama |
| `VectorStore` | Guardar/buscar vectores | `vectorize`, `s3vectors` | OpenSearch Serverless, pgvector, Pinecone, Qdrant |

Variables que seleccionan cada adaptador:

```
SECRETS_PROVIDER = aws_secrets_manager | env
OBJECT_PROVIDER  = s3 | local
EMBEDDING_PROVIDER = cloudflare | bedrock
LLM_PROVIDER       = cloudflare | bedrock
VECTOR_PROVIDER    = vectorize | s3vectors
```

---

## 5. Estructura del repositorio

```
rag-hibrido/
├── README.md
├── template.yaml                  # AWS SAM (infra)
├── samconfig.toml                 # (opcional) config de despliegue
├── src/
│   ├── requirements.txt           # pypdf (solo si procesas PDFs)
│   └── rag/
│       ├── __init__.py
│       ├── cli.py                 # CLI local para pruebas
│       ├── core/
│       │   ├── __init__.py
│       │   ├── errors.py
│       │   ├── models.py
│       │   ├── settings.py
│       │   ├── interfaces.py
│       │   ├── registry.py
│       │   └── container.py
│       ├── providers/
│       │   ├── __init__.py
│       │   ├── local.py           # EnvSecrets + LocalObjectStore
│       │   ├── cloudflare/
│       │   │   ├── __init__.py
│       │   │   ├── client.py
│       │   │   ├── embeddings.py
│       │   │   ├── llm.py
│       │   │   └── vectorize.py
│       │   └── aws/
│       │       ├── __init__.py
│       │       ├── secrets.py
│       │       ├── s3_objects.py
│       │       ├── bedrock_embeddings.py
│       │       ├── bedrock_llm.py
│       │       └── s3_vectors.py
│       ├── services/
│       │   ├── __init__.py
│       │   ├── chunking.py
│       │   ├── extraction.py
│       │   ├── ingestion.py
│       │   ├── query.py
│       │   └── reindex.py
│       └── handlers/
│           ├── __init__.py
│           ├── ingest.py
│           ├── query.py
│           └── reindex.py
├── tests/
│   ├── fakes.py
│   └── test_query_service.py
└── eval/
    ├── golden.jsonl               # preguntas de referencia
    └── run_eval.py
```

Crea los archivos `__init__.py` vacíos donde corresponda.

---

## 6. Prerrequisitos

### 6.1 Herramientas locales

- Python 3.14
- AWS CLI v2 configurado (`aws configure`)
- AWS SAM CLI (`sam --version`)
- Node.js 26 (solo para `wrangler`, la CLI de Cloudflare)
- Una cuenta de Cloudflare con **Workers AI** y **Vectorize** disponibles

### 6.2 Cuenta de Cloudflare

Necesitas dos datos:

1. **Account ID**: Dashboard → Workers & Pages → panel derecho.
2. **API Token** con permisos de **Workers AI** y **Vectorize (Edit)**. Créalo en *My Profile → API Tokens → Create Token*. Usa el menor alcance posible: restringe el token a tu cuenta.

### 6.3 Cuenta de AWS

- Región elegida (ejemplo: `us-east-1`). Usa **la misma región** para S3, Lambda y, más adelante, Bedrock/S3 Vectors.
- Permisos para crear S3, Lambda, API Gateway, IAM, Secrets Manager y CloudFormation.

---

## 7. Configuración (variables de entorno y secretos)

### 7.1 Variables de entorno

| Variable | Default | Descripción |
|---|---|---|
| `SECRETS_PROVIDER` | `aws_secrets_manager` | `aws_secrets_manager` o `env` |
| `OBJECT_PROVIDER` | `s3` | `s3` o `local` |
| `EMBEDDING_PROVIDER` | `cloudflare` | `cloudflare` o `bedrock` |
| `LLM_PROVIDER` | `cloudflare` | `cloudflare` o `bedrock` |
| `VECTOR_PROVIDER` | `vectorize` | `vectorize` o `s3vectors` |
| `DOCS_BUCKET` | (requerido con `s3`) | Bucket de documentos y chunks |
| `DOCS_PREFIX` | `docs/` | Prefijo de documentos fuente |
| `CHUNKS_PREFIX` | `chunks/` | Prefijo de manifiestos de chunks |
| `INDEX_PREFIX` | `docs` | Prefijo del nombre del índice |
| `INDEX_NAME` | vacío | Si se define, **anula** el nombre derivado (útil para blue/green) |
| `VECTOR_METRIC` | `cosine` | `cosine`, `euclidean` o `dotproduct` (Vectorize); S3 Vectors soporta `cosine` y `euclidean` |
| `CHUNK_SIZE` | `1000` | Caracteres por chunk |
| `CHUNK_OVERLAP` | `150` | Solape en caracteres |
| `TOP_K` | `5` | Fragmentos recuperados |
| `MIN_SCORE` | `0.0` | Umbral mínimo de similitud (ver nota de scores) |
| `STORE_TEXT_IN_VECTOR` | `true` | Guarda el texto del chunk en la metadata del vector |
| `MAX_TEXT_BYTES` | `6000` | Límite de bytes de texto en metadata |
| `LLM_TEMPERATURE` | `0.2` | Temperatura de generación |
| `LLM_MAX_TOKENS` | `700` | Máx. tokens de salida |
| `APP_SECRET_NAME` | vacío | Si se define, exige header `x-api-key` |
| `LOG_LEVEL` | `INFO` | Nivel de logs |

**Variables específicas de Cloudflare**

| Variable | Default | Descripción |
|---|---|---|
| `CLOUDFLARE_SECRET_NAME` | `rag/cloudflare` | Secreto con `{"account_id": "...", "api_token": "..."}` |
| `CF_EMBED_MODEL` | `@cf/baai/bge-m3` | Modelo de embeddings |
| `CF_EMBED_DIMENSIONS` | `1024` | Dimensiones del modelo |
| `CF_LLM_MODEL` | `@cf/meta/llama-3.3-70b-instruct-fp8-fast` | Modelo de generación (verifica el nombre vigente en el catálogo) |

**Variables específicas de AWS / Bedrock**

| Variable | Default | Descripción |
|---|---|---|
| `AWS_REGION` | (la de Lambda) | Región |
| `BEDROCK_EMBED_MODEL_ID` | `amazon.titan-embed-text-v2:0` | Modelo de embeddings |
| `BEDROCK_EMBED_DIMENSIONS` | `1024` | `256`, `512` o `1024` en Titan v2 |
| `BEDROCK_LLM_MODEL_ID` | `amazon.nova-lite-v1:0` | Modelo o *inference profile* (ej. `us.amazon.nova-lite-v1:0`) |
| `S3VECTORS_BUCKET` | (requerido con `s3vectors`) | Nombre del *vector bucket* |

> **Nota:** verifica siempre los IDs de modelos y su disponibilidad por región en la consola de cada servicio; cambian con el tiempo.

### 7.2 Secretos en Secrets Manager

```bash
aws secretsmanager create-secret \
  --name rag/cloudflare \
  --secret-string '{"account_id":"TU_ACCOUNT_ID","api_token":"TU_TOKEN"}'

# Opcional: API key propia para proteger tu endpoint
aws secretsmanager create-secret \
  --name rag/app \
  --secret-string "{\"api_key\":\"$(openssl rand -hex 24)\"}"
```

> El token de Cloudflare **nunca** va en variables de entorno de Lambda ni en el repositorio.

---

## 8. Código: núcleo (`core`)

### 8.1 `src/rag/core/errors.py`

```python
class RagError(Exception):
    """Error base de la aplicación."""


class ConfigError(RagError):
    """Configuración inválida o incompleta."""


class ProviderError(RagError):
    """Fallo de un provider externo (Cloudflare, Bedrock, S3...)."""

    def __init__(self, message: str, *, retryable: bool = False, status: int | None = None):
        super().__init__(message)
        self.retryable = retryable
        self.status = status
```

### 8.2 `src/rag/core/models.py`

```python
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class Chunk:
    id: str
    doc_id: str
    index: int
    source: str
    text: str


@dataclass
class VectorRecord:
    id: str
    values: list[float]
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class SearchHit:
    id: str
    score: float  # convención global: MAYOR = MÁS SIMILAR
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def text(self) -> str:
        return str(self.metadata.get("text", ""))

    @property
    def source(self) -> str:
        return str(self.metadata.get("source", ""))


@dataclass
class ChatMessage:
    role: str  # "system" | "user" | "assistant"
    content: str


@dataclass
class GenerationResult:
    text: str
    usage: dict[str, Any] | None = None
```

### 8.3 `src/rag/core/settings.py`

```python
from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Mapping

DEFAULT_SYSTEM_PROMPT = (
    "Eres un asistente que responde SOLO con base en el contexto proporcionado. "
    "Si la respuesta no está en el contexto, di claramente que no la encuentras. "
    "Responde en el mismo idioma de la pregunta. "
    "Cuando uses información del contexto, cita el número del fragmento, por ejemplo [1]."
)


def _bool(value: str | None, default: bool) -> bool:
    if value is None or value == "":
        return default
    return value.strip().lower() in {"1", "true", "yes", "si", "sí"}


@dataclass(frozen=True)
class Settings:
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
        e = dict(os.environ if env is None else env)
        return cls(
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
```

### 8.4 `src/rag/core/interfaces.py`

```python
from __future__ import annotations

import re
from abc import ABC, abstractmethod
from typing import Any, Sequence

from .models import ChatMessage, GenerationResult, SearchHit, VectorRecord


def slug(value: str) -> str:
    """Minúsculas, solo [a-z0-9-]. Válido para nombres de índice en Vectorize y S3 Vectors."""
    return re.sub(r"[^a-z0-9]+", "-", value.lower()).strip("-")


class SecretsProvider(ABC):
    @abstractmethod
    def get_json(self, name: str) -> dict[str, Any]:
        """Devuelve un secreto JSON como diccionario."""


class ObjectStore(ABC):
    @abstractmethod
    def get(self, key: str) -> bytes: ...

    @abstractmethod
    def put(self, key: str, data: bytes, content_type: str = "application/octet-stream") -> None: ...

    @abstractmethod
    def delete(self, key: str) -> None: ...

    @abstractmethod
    def exists(self, key: str) -> bool: ...

    @abstractmethod
    def list_keys(self, prefix: str, start_after: str = "", limit: int = 1000) -> list[str]:
        """Claves ordenadas lexicográficamente, posteriores a `start_after`."""


class EmbeddingProvider(ABC):
    name: str  # identificador del provider ("cloudflare", "bedrock"...)
    model_id: str
    dimensions: int
    max_batch_size: int = 32

    @property
    def fingerprint(self) -> str:
        """Identifica de forma única el espacio vectorial. Dos fingerprints distintos NUNCA comparten índice."""
        return slug(f"{self.name}-{self.model_id}-{self.dimensions}")

    @abstractmethod
    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        """Embeddings de documentos (lote de a lo sumo `max_batch_size`)."""

    def embed_query(self, text: str) -> list[float]:
        """Por defecto igual que documentos; sobrescribir si el modelo distingue query/document."""
        return self.embed_documents([text])[0]


class LLMProvider(ABC):
    name: str
    model_id: str

    @abstractmethod
    def generate(
        self,
        messages: Sequence[ChatMessage],
        *,
        temperature: float = 0.2,
        max_tokens: int = 700,
    ) -> GenerationResult: ...


class VectorStore(ABC):
    name: str

    def __init__(self) -> None:
        self.index_name: str = ""

    def bind(self, index_name: str) -> "VectorStore":
        """Asocia el store a un índice concreto. Devuelve self para encadenar."""
        self.index_name = index_name
        return self

    @abstractmethod
    def ensure_index(self, dimensions: int, metric: str = "cosine") -> None:
        """Crea el índice si no existe; falla si existe con otras dimensiones."""

    @abstractmethod
    def upsert(self, records: Sequence[VectorRecord]) -> None: ...

    @abstractmethod
    def query(
        self,
        vector: Sequence[float],
        top_k: int,
        filter: dict[str, Any] | None = None,
    ) -> list[SearchHit]:
        """Devuelve hits ordenados de MAYOR a MENOR similitud (score normalizado)."""

    @abstractmethod
    def delete(self, ids: Sequence[str]) -> None: ...
```

### 8.5 `src/rag/core/registry.py`

```python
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
    },
    "llm": {
        "cloudflare": "rag.providers.cloudflare.llm:CloudflareLLM",
        "bedrock": "rag.providers.aws.bedrock_llm:BedrockLLM",
    },
    "vector": {
        "vectorize": "rag.providers.cloudflare.vectorize:VectorizeStore",
        "s3vectors": "rag.providers.aws.s3_vectors:S3VectorsStore",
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
```

### 8.6 `src/rag/core/container.py`

```python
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


@lru_cache(maxsize=1)
def get_container() -> Container:
    """Singleton por contenedor de Lambda (se reutiliza en invocaciones 'warm')."""
    return build_container()
```

---

## 9. Código: providers de Cloudflare

### 9.1 `src/rag/providers/cloudflare/client.py`

Cliente HTTP único y compartido por los tres providers de Cloudflare (credenciales leídas una sola vez por cold start).

```python
from __future__ import annotations

import json
import logging
import random
import time
import urllib.error
import urllib.request
from typing import Any

from rag.core.errors import ConfigError, ProviderError
from rag.core.settings import Settings

log = logging.getLogger(__name__)

_CLIENTS: dict[tuple[str, str], "CloudflareClient"] = {}


class CloudflareClient:
    def __init__(self, account_id: str, api_token: str, timeout: int = 60, max_retries: int = 3):
        self.account_id = account_id
        self._token = api_token
        self.timeout = timeout
        self.max_retries = max_retries

    def request(self, method: str, path: str, body: Any = None,
                content_type: str = "application/json") -> Any:
        url = f"https://api.cloudflare.com/client/v4/accounts/{self.account_id}{path}"
        data = None
        if body is not None:
            data = bytes(body) if isinstance(body, (bytes, bytearray)) else json.dumps(body).encode()

        for attempt in range(self.max_retries + 1):
            req = urllib.request.Request(
                url, data=data, method=method,
                headers={"Authorization": f"Bearer {self._token}", "Content-Type": content_type},
            )
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    payload = json.loads(resp.read())
                if payload.get("success") is False:
                    raise ProviderError(f"Cloudflare error: {payload.get('errors')}", retryable=False)
                return payload.get("result")
            except urllib.error.HTTPError as exc:
                detail = exc.read().decode("utf-8", "replace")[:500]
                retryable = exc.code in (429, 500, 502, 503, 504)
                if retryable and attempt < self.max_retries:
                    self._sleep(attempt)
                    continue
                raise ProviderError(f"Cloudflare HTTP {exc.code}: {detail}",
                                    retryable=retryable, status=exc.code) from exc
            except (urllib.error.URLError, TimeoutError) as exc:
                if attempt < self.max_retries:
                    self._sleep(attempt)
                    continue
                raise ProviderError(f"Cloudflare red/timeout: {exc}", retryable=True) from exc
        raise ProviderError("Reintentos agotados", retryable=True)  # no debería alcanzarse

    @staticmethod
    def _sleep(attempt: int) -> None:
        time.sleep(0.5 * (2 ** attempt) + random.random() * 0.25)


def get_client(settings: Settings, secrets) -> CloudflareClient:
    secret_name = settings.get("CLOUDFLARE_SECRET_NAME", "rag/cloudflare")
    if secrets is None:
        raise ConfigError("Se requiere un SecretsProvider para Cloudflare")
    creds = secrets.get_json(secret_name)
    try:
        account_id, token = creds["account_id"], creds["api_token"]
    except KeyError as exc:
        raise ConfigError(f"El secreto '{secret_name}' debe contener account_id y api_token") from exc
    key = (account_id, secret_name)
    if key not in _CLIENTS:
        _CLIENTS[key] = CloudflareClient(account_id, token)
    return _CLIENTS[key]
```

### 9.2 `src/rag/providers/cloudflare/embeddings.py`

```python
from __future__ import annotations

from typing import Sequence

from rag.core.interfaces import EmbeddingProvider
from rag.core.settings import Settings

from .client import CloudflareClient, get_client


class CloudflareEmbeddings(EmbeddingProvider):
    name = "cloudflare"
    max_batch_size = 50

    def __init__(self, client: CloudflareClient, model_id: str, dimensions: int):
        self._client = client
        self.model_id = model_id
        self.dimensions = dimensions

    @classmethod
    def from_settings(cls, settings: Settings, secrets) -> "CloudflareEmbeddings":
        return cls(
            get_client(settings, secrets),
            settings.get("CF_EMBED_MODEL", "@cf/baai/bge-m3"),
            int(settings.get("CF_EMBED_DIMENSIONS", "1024")),
        )

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        result = self._client.request("POST", f"/ai/run/{self.model_id}", {"text": list(texts)})
        vectors = result["data"]
        if len(vectors) != len(texts):
            raise ValueError("Cloudflare devolvió un número distinto de embeddings")
        return vectors
```

### 9.3 `src/rag/providers/cloudflare/llm.py`

```python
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
```

### 9.4 `src/rag/providers/cloudflare/vectorize.py`

```python
from __future__ import annotations

import json
from typing import Any, Sequence

from rag.core.errors import ConfigError, ProviderError
from rag.core.interfaces import VectorStore
from rag.core.models import SearchHit, VectorRecord
from rag.core.settings import Settings

from .client import CloudflareClient, get_client


class VectorizeStore(VectorStore):
    """Cloudflare Vectorize (API v2). Cosine: score alto = más similar (ya normalizado)."""

    name = "vectorize"
    UPSERT_BATCH = 500  # mantener lotes moderados; el límite exacto depende del plan

    def __init__(self, client: CloudflareClient):
        super().__init__()
        self._client = client

    @classmethod
    def from_settings(cls, settings: Settings, secrets) -> "VectorizeStore":
        return cls(get_client(settings, secrets))

    def _path(self, suffix: str = "") -> str:
        return f"/vectorize/v2/indexes/{self.index_name}{suffix}"

    def ensure_index(self, dimensions: int, metric: str = "cosine") -> None:
        try:
            info = self._client.request("GET", self._path())
            existing = (info or {}).get("config", {}).get("dimensions")
            if existing and int(existing) != dimensions:
                raise ConfigError(
                    f"El índice '{self.index_name}' tiene {existing} dimensiones y el provider usa {dimensions}"
                )
        except ProviderError as exc:
            if exc.status != 404:
                raise
            self._client.request(
                "POST", "/vectorize/v2/indexes",
                {"name": self.index_name,
                 "description": "RAG index",
                 "config": {"dimensions": dimensions, "metric": metric}},
            )

    def upsert(self, records: Sequence[VectorRecord]) -> None:
        for i in range(0, len(records), self.UPSERT_BATCH):
            batch = records[i:i + self.UPSERT_BATCH]
            ndjson = "\n".join(
                json.dumps({"id": r.id, "values": r.values, "metadata": r.metadata}) for r in batch
            ).encode()
            self._client.request("POST", self._path("/upsert"), ndjson, "application/x-ndjson")

    def query(self, vector: Sequence[float], top_k: int,
              filter: dict[str, Any] | None = None) -> list[SearchHit]:
        body: dict[str, Any] = {"vector": list(vector), "topK": top_k, "returnMetadata": "all"}
        if filter:
            body["filter"] = filter
        result = self._client.request("POST", self._path("/query"), body)
        return [SearchHit(m["id"], float(m["score"]), m.get("metadata") or {})
                for m in (result or {}).get("matches", [])]

    def delete(self, ids: Sequence[str]) -> None:
        ids = list(ids)
        for i in range(0, len(ids), 500):
            self._client.request("POST", self._path("/delete_by_ids"), {"ids": ids[i:i + 500]})
```

> **Notas de Vectorize**
> - El `id` de un vector admite como máximo **64 bytes**. Por eso los IDs se generan con hash corto (ver §11).
> - Los límites de metadata por vector son de ~10 KiB: por eso se trunca el texto.
> - Las escrituras en Vectorize v2 son **asíncronas**: tras un upsert, los vectores pueden tardar unos segundos en aparecer en las consultas.
> - Para filtrar por un campo de metadata (ej. `source`) debes crear primero un *metadata index* **antes** de insertar los vectores (ver §14).

---

## 10. Código: providers de AWS (incluye Bedrock, listos para el cambio)

### 10.1 `src/rag/providers/aws/secrets.py`

```python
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
            self._cache[name] = json.loads(value)
        return self._cache[name]
```

### 10.2 `src/rag/providers/aws/s3_objects.py`

```python
from __future__ import annotations

import boto3
from botocore.exceptions import ClientError

from rag.core.interfaces import ObjectStore
from rag.core.settings import Settings


class S3ObjectStore(ObjectStore):
    def __init__(self, bucket: str, region: str | None = None):
        self.bucket = bucket
        self._s3 = boto3.client("s3", region_name=region)

    @classmethod
    def from_settings(cls, settings: Settings, secrets=None) -> "S3ObjectStore":
        return cls(settings.require("DOCS_BUCKET"), settings.get("AWS_REGION"))

    def get(self, key: str) -> bytes:
        return self._s3.get_object(Bucket=self.bucket, Key=key)["Body"].read()

    def put(self, key: str, data: bytes, content_type: str = "application/octet-stream") -> None:
        self._s3.put_object(Bucket=self.bucket, Key=key, Body=data, ContentType=content_type)

    def delete(self, key: str) -> None:
        self._s3.delete_object(Bucket=self.bucket, Key=key)

    def exists(self, key: str) -> bool:
        try:
            self._s3.head_object(Bucket=self.bucket, Key=key)
            return True
        except ClientError as exc:
            if exc.response["Error"]["Code"] in ("404", "NoSuchKey", "NotFound"):
                return False
            raise

    def list_keys(self, prefix: str, start_after: str = "", limit: int = 1000) -> list[str]:
        resp = self._s3.list_objects_v2(
            Bucket=self.bucket, Prefix=prefix, StartAfter=start_after, MaxKeys=min(limit, 1000)
        )
        return [o["Key"] for o in resp.get("Contents", [])]
```

### 10.3 `src/rag/providers/aws/bedrock_embeddings.py`

Soporta **Titan Text Embeddings v2** y **Cohere Embed (v3)**. Cada familia de modelos es un *adaptador interno* distinto, también extensible.

```python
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
            self.max_batch_size = 16   # Titan: 1 texto por llamada; paralelizamos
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

    # ---- API pública ----
    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return self._embed(list(texts), "search_document")

    def embed_query(self, text: str) -> list[float]:
        return self._embed([text], "search_query")[0]

    # ---- internos ----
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
        except Exception as exc:  # botocore.exceptions.ClientError y otros
            code = getattr(exc, "response", {}).get("Error", {}).get("Code", "")
            raise ProviderError(f"Bedrock embeddings: {exc}",
                                retryable=code in {"ThrottlingException", "ServiceUnavailableException"}) from exc

    def _titan_one(self, text: str) -> list[float]:
        out = self._invoke({"inputText": text, "dimensions": self.dimensions, "normalize": True})
        return out["embedding"]

    def _cohere(self, texts: list[str], input_type: str) -> list[list[float]]:
        out = self._invoke({"texts": texts, "input_type": input_type, "truncate": "END"})
        return out["embeddings"]
```

### 10.4 `src/rag/providers/aws/bedrock_llm.py`

Usa la **Converse API**, que unifica el formato para todos los modelos de chat de Bedrock (Nova, Claude, Llama, etc.). Cambiar de modelo = cambiar `BEDROCK_LLM_MODEL_ID`.

```python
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
```

### 10.5 `src/rag/providers/aws/s3_vectors.py`

```python
from __future__ import annotations

from typing import Any, Sequence

import boto3

from rag.core.errors import ConfigError
from rag.core.interfaces import VectorStore
from rag.core.models import SearchHit, VectorRecord
from rag.core.settings import Settings


class S3VectorsStore(VectorStore):
    """Amazon S3 Vectors. La API devuelve DISTANCIA (menor = más cercano): se normaliza a score."""

    name = "s3vectors"
    BATCH = 500

    def __init__(self, vector_bucket: str, region: str | None = None):
        super().__init__()
        self.vector_bucket = vector_bucket
        self._metric = "cosine"
        self._c = boto3.client("s3vectors", region_name=region)

    @classmethod
    def from_settings(cls, settings: Settings, secrets=None) -> "S3VectorsStore":
        return cls(settings.require("S3VECTORS_BUCKET"), settings.get("AWS_REGION"))

    def ensure_index(self, dimensions: int, metric: str = "cosine") -> None:
        if metric not in ("cosine", "euclidean"):
            raise ConfigError("S3 Vectors solo soporta cosine o euclidean")
        self._metric = metric
        try:
            info = self._c.get_index(vectorBucketName=self.vector_bucket, indexName=self.index_name)
            existing = info["index"]["dimension"]
            if existing != dimensions:
                raise ConfigError(
                    f"El índice '{self.index_name}' tiene {existing} dimensiones; se esperaban {dimensions}")
        except self._c.exceptions.NotFoundException:
            self._c.create_index(
                vectorBucketName=self.vector_bucket,
                indexName=self.index_name,
                dataType="float32",
                dimension=dimensions,
                distanceMetric=metric,
                # El texto no se usa para filtrar: lo marcamos no filtrable para ahorrar límite de metadata filtrable.
                metadataConfiguration={"nonFilterableMetadataKeys": ["text"]},
            )

    def upsert(self, records: Sequence[VectorRecord]) -> None:
        for i in range(0, len(records), self.BATCH):
            batch = records[i:i + self.BATCH]
            self._c.put_vectors(
                vectorBucketName=self.vector_bucket,
                indexName=self.index_name,
                vectors=[{"key": r.id, "data": {"float32": r.values}, "metadata": r.metadata}
                         for r in batch],
            )

    def query(self, vector: Sequence[float], top_k: int,
              filter: dict[str, Any] | None = None) -> list[SearchHit]:
        kwargs: dict[str, Any] = dict(
            vectorBucketName=self.vector_bucket, indexName=self.index_name,
            queryVector={"float32": list(vector)}, topK=top_k,
            returnMetadata=True, returnDistance=True,
        )
        if filter:
            kwargs["filter"] = filter
        resp = self._c.query_vectors(**kwargs)
        hits = []
        for v in resp.get("vectors", []):
            dist = float(v.get("distance", 0.0))
            score = 1.0 - dist if self._metric == "cosine" else -dist   # mayor = más similar
            hits.append(SearchHit(v["key"], score, v.get("metadata") or {}))
        return sorted(hits, key=lambda h: h.score, reverse=True)

    def delete(self, ids: Sequence[str]) -> None:
        ids = list(ids)
        for i in range(0, len(ids), self.BATCH):
            self._c.delete_vectors(vectorBucketName=self.vector_bucket, indexName=self.index_name,
                                   keys=ids[i:i + self.BATCH])
```

> **Importante:** `ensure_index` fija la métrica en la instancia. En la Lambda de consulta (que no llama a `ensure_index`), la métrica es la configurada en `VECTOR_METRIC`; mantén ese valor consistente con el índice creado. Si usas `cosine` (por defecto) no hay nada que hacer.

### 10.6 `src/rag/providers/local.py`

Útil para desarrollo local y pruebas.

```python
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
        keys = sorted(str(p.relative_to(self.root)) for p in self.root.rglob("*") if p.is_file())
        return [k for k in keys if k.startswith(prefix) and k > start_after][:limit]
```

---

## 11. Código: servicios de negocio

Estos módulos **no importan ningún provider concreto**. Solo usan el `Container`.

### 11.1 `src/rag/services/chunking.py`

```python
from __future__ import annotations

import re


def normalize(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def split_text(text: str, size: int = 1000, overlap: int = 150) -> list[str]:
    """Divide en chunks de ~`size` caracteres intentando cortar en párrafo, línea o frase."""
    if overlap >= size:
        raise ValueError("CHUNK_OVERLAP debe ser menor que CHUNK_SIZE")
    text = normalize(text)
    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            window = text[start:end]
            cut = max(window.rfind("\n\n"), window.rfind(". "), window.rfind("\n"))
            if cut > size * 0.5:          # solo si el corte natural no deja un chunk diminuto
                end = start + cut + 1
        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)   # garantiza avance
    return chunks
```

### 11.2 `src/rag/services/extraction.py`

```python
from __future__ import annotations

import io
import os

from rag.core.errors import RagError

TEXT_EXT = {".txt", ".md", ".csv", ".json", ".html", ".htm", ".log"}


def extract_text(key: str, data: bytes) -> str:
    ext = os.path.splitext(key)[1].lower()
    if ext in TEXT_EXT:
        return data.decode("utf-8", errors="replace")
    if ext == ".pdf":
        try:
            from pypdf import PdfReader  # dependencia opcional (src/requirements.txt)
        except ImportError as exc:
            raise RagError("Para PDFs instala 'pypdf' en el paquete de la Lambda") from exc
        reader = PdfReader(io.BytesIO(data))
        return "\n\n".join((page.extract_text() or "") for page in reader.pages)
    if ext == ".docx":
        try:
            import docx  # python-docx, opcional
        except ImportError as exc:
            raise RagError("Para .docx instala 'python-docx'") from exc
        document = docx.Document(io.BytesIO(data))
        return "\n".join(p.text for p in document.paragraphs)
    raise RagError(f"Extensión no soportada: {ext or '(sin extensión)'}")
```

> Para PDFs escaneados (imágenes) la extracción de texto devuelve vacío: añade un extractor basado en **Amazon Textract** (es un servicio de AWS que no es de IA "generativa", pero sí de ML; si quieres mantenerlo fuera, usa OCR local o preprocesa los PDFs). Este es otro punto de extensión natural.

### 11.3 `src/rag/services/ingestion.py`

```python
from __future__ import annotations

import hashlib
import json
import logging

from rag.core.container import Container
from rag.core.models import VectorRecord
from rag.services.chunking import split_text
from rag.services.extraction import extract_text

log = logging.getLogger(__name__)


def doc_id_for(key: str) -> str:
    """ID corto y estable por documento (los IDs de Vectorize admiten máx. 64 bytes)."""
    return hashlib.sha1(key.encode("utf-8")).hexdigest()[:16]


def truncate_utf8(text: str, max_bytes: int) -> str:
    raw = text.encode("utf-8")
    return text if len(raw) <= max_bytes else raw[:max_bytes].decode("utf-8", "ignore")


def build_metadata(c: Container, source: str, doc_id: str, index: int, text: str) -> dict:
    meta = {"source": source, "doc_id": doc_id, "chunk_index": index}
    if c.settings.store_text_in_vector:
        meta["text"] = truncate_utf8(text, c.settings.max_text_bytes)
    return meta


def manifest_key(c: Container, doc_id: str) -> str:
    return f"{c.settings.chunks_prefix}{doc_id}.jsonl"


def read_manifest(c: Container, key: str) -> list[dict]:
    if not c.objects.exists(key):
        return []
    lines = c.objects.get(key).decode("utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def write_manifest(c: Container, key: str, rows: list[dict]) -> None:
    body = "\n".join(json.dumps(r, ensure_ascii=False) for r in rows).encode("utf-8")
    c.objects.put(key, body, "application/x-ndjson")


def embed_and_upsert(c: Container, rows: list[dict]) -> int:
    """Embebe y guarda filas de manifiesto [{id, source, doc_id, index, text}]. Devuelve nº de vectores."""
    batch_size = c.embeddings.max_batch_size
    total = 0
    for i in range(0, len(rows), batch_size):
        batch = rows[i:i + batch_size]
        vectors = c.embeddings.embed_documents([r["text"] for r in batch])
        c.vectors.upsert([
            VectorRecord(r["id"], v, build_metadata(c, r["source"], r["doc_id"], r["index"], r["text"]))
            for r, v in zip(batch, vectors)
        ])
        total += len(batch)
    return total


class IngestionService:
    def __init__(self, container: Container):
        self.c = container

    def ingest_key(self, key: str) -> dict:
        s = self.c.settings
        data = self.c.objects.get(key)
        text = extract_text(key, data)
        doc_id = doc_id_for(key)
        pieces = split_text(text, s.chunk_size, s.chunk_overlap)

        rows = [{"id": f"{doc_id}-{i:05d}", "doc_id": doc_id, "index": i, "source": key, "text": piece}
                for i, piece in enumerate(pieces)]

        mkey = manifest_key(self.c, doc_id)
        previous_ids = {r["id"] for r in read_manifest(self.c, mkey)}

        write_manifest(self.c, mkey, rows)                       # fuente de verdad, independiente del provider
        self.c.vectors.ensure_index(self.c.embeddings.dimensions, s.metric)
        n = embed_and_upsert(self.c, rows)

        stale = list(previous_ids - {r["id"] for r in rows})     # chunks que ya no existen
        if stale:
            self.c.vectors.delete(stale)

        log.info("ingest ok key=%s chunks=%d stale_deleted=%d index=%s",
                 key, n, len(stale), self.c.index_name)
        return {"key": key, "doc_id": doc_id, "chunks": n, "stale_deleted": len(stale)}

    def remove_key(self, key: str) -> dict:
        doc_id = doc_id_for(key)
        mkey = manifest_key(self.c, doc_id)
        ids = [r["id"] for r in read_manifest(self.c, mkey)]
        if ids:
            self.c.vectors.delete(ids)
        self.c.objects.delete(mkey)
        log.info("remove ok key=%s vectors=%d", key, len(ids))
        return {"key": key, "deleted": len(ids)}
```

### 11.4 `src/rag/services/query.py`

```python
from __future__ import annotations

import logging
import time

from rag.core.container import Container
from rag.core.models import ChatMessage

log = logging.getLogger(__name__)

NO_INFO = "No encontré información relevante en los documentos para responder esa pregunta."


class QueryService:
    def __init__(self, container: Container):
        self.c = container

    def ask(self, question: str, top_k: int | None = None) -> dict:
        s = self.c.settings
        timings: dict[str, int] = {}

        t = time.perf_counter()
        qvec = self.c.embeddings.embed_query(question)
        timings["embed_ms"] = int((time.perf_counter() - t) * 1000)

        t = time.perf_counter()
        hits = self.c.vectors.query(qvec, top_k or s.top_k)
        timings["search_ms"] = int((time.perf_counter() - t) * 1000)

        hits = [h for h in hits if h.score >= s.min_score and h.text]
        if not hits:
            return {"respuesta": NO_INFO, "fuentes": [], "timings": timings}

        context = "\n\n".join(f"[{i}] (fuente: {h.source})\n{h.text}" for i, h in enumerate(hits, 1))
        messages = [
            ChatMessage("system", s.system_prompt),
            ChatMessage("user", f"Contexto:\n{context}\n\nPregunta: {question}"),
        ]

        t = time.perf_counter()
        result = self.c.llm.generate(messages, temperature=s.temperature, max_tokens=s.max_tokens)
        timings["llm_ms"] = int((time.perf_counter() - t) * 1000)

        log.info("query ok hits=%d timings=%s providers=%s/%s/%s", len(hits), timings,
                 self.c.embeddings.name, self.c.vectors.name, self.c.llm.name)
        return {
            "respuesta": result.text,
            "fuentes": [{"n": i, "fuente": h.source, "score": round(h.score, 4)}
                        for i, h in enumerate(hits, 1)],
            "timings": timings,
        }
```

> **Nota sobre `MIN_SCORE`:** los scores de similitud coseno de distintos modelos **no son comparables**. Un umbral que funciona con `bge-m3` puede ser demasiado alto o bajo con Titan v2. Al migrar, recalibra `MIN_SCORE` con tu set de evaluación (§17). Déjalo en `0.0` si no lo necesitas.

### 11.5 `src/rag/services/reindex.py`

```python
from __future__ import annotations

import logging
import time
from typing import Callable

from rag.core.container import Container
from rag.services.ingestion import embed_and_upsert, read_manifest

log = logging.getLogger(__name__)


class ReindexService:
    """Reconstruye el índice activo a partir de los manifiestos de chunks en S3."""

    def __init__(self, container: Container):
        self.c = container

    def run(self, start_after: str = "", limit: int = 200,
            time_left_ms: Callable[[], int] | None = None, reserve_ms: int = 60_000) -> dict:
        self.c.vectors.ensure_index(self.c.embeddings.dimensions, self.c.settings.metric)
        keys = self.c.objects.list_keys(self.c.settings.chunks_prefix, start_after, limit)
        processed, vectors, last = 0, 0, start_after
        for key in keys:
            if time_left_ms and time_left_ms() < reserve_ms:
                break                                  # devolvemos el cursor para continuar
            rows = read_manifest(self.c, key)
            vectors += embed_and_upsert(self.c, rows)
            processed += 1
            last = key
        done = processed == len(keys) and len(keys) < limit
        log.info("reindex lote docs=%d vectors=%d index=%s done=%s",
                 processed, vectors, self.c.index_name, done)
        return {"processed": processed, "vectors": vectors,
                "next": None if done else last, "index": self.c.index_name}
```

---

## 12. Código: handlers de Lambda y CLI local

### 12.1 `src/rag/handlers/ingest.py`

```python
from __future__ import annotations

import logging
import urllib.parse

from rag.core.container import get_container
from rag.services.ingestion import IngestionService

logging.getLogger().setLevel(logging.INFO)
log = logging.getLogger(__name__)


def handler(event, context):
    svc = IngestionService(get_container())
    results = []
    for rec in event.get("Records", []):
        key = urllib.parse.unquote_plus(rec["s3"]["object"]["key"])
        name = rec["eventName"]
        if name.startswith("ObjectRemoved"):
            results.append(svc.remove_key(key))
        else:
            results.append(svc.ingest_key(key))
    return {"results": results}
```

### 12.2 `src/rag/handlers/query.py`

```python
from __future__ import annotations

import base64
import hmac
import json
import logging

from rag.core.container import get_container
from rag.core.errors import ProviderError
from rag.services.query import QueryService

logging.getLogger().setLevel(logging.INFO)
log = logging.getLogger(__name__)

MAX_QUESTION_CHARS = 2000


def _resp(status: int, body: dict) -> dict:
    return {"statusCode": status,
            "headers": {"Content-Type": "application/json; charset=utf-8"},
            "body": json.dumps(body, ensure_ascii=False)}


def _authorized(c, headers: dict) -> bool:
    secret_name = c.settings.get("APP_SECRET_NAME")
    if not secret_name:
        return True                                   # protección desactivada
    expected = c.secrets.get_json(secret_name).get("api_key", "")
    provided = {k.lower(): v for k, v in (headers or {}).items()}.get("x-api-key", "")
    return bool(expected) and hmac.compare_digest(expected, provided)


def handler(event, context):
    c = get_container()
    if not _authorized(c, event.get("headers")):
        return _resp(401, {"error": "No autorizado"})

    raw = event.get("body") or "{}"
    if event.get("isBase64Encoded"):
        raw = base64.b64decode(raw).decode("utf-8")
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError:
        return _resp(400, {"error": "JSON inválido"})

    question = payload.get("pregunta")
    if not isinstance(question, str) or not question.strip():
        return _resp(400, {"error": "Falta el campo 'pregunta'"})
    if len(question) > MAX_QUESTION_CHARS:
        return _resp(400, {"error": f"La pregunta excede {MAX_QUESTION_CHARS} caracteres"})

    top_k = payload.get("top_k")
    top_k = min(int(top_k), 10) if isinstance(top_k, int) and top_k > 0 else None

    try:
        return _resp(200, QueryService(c).ask(question.strip(), top_k))
    except ProviderError as exc:
        log.error("provider error: %s (retryable=%s)", exc, exc.retryable)
        return _resp(502, {"error": "El servicio de IA no está disponible, inténtalo de nuevo."})
    except Exception:
        log.exception("error inesperado")
        return _resp(500, {"error": "Error interno"})
```

### 12.3 `src/rag/handlers/reindex.py`

```python
from __future__ import annotations

import logging

from rag.core.container import get_container
from rag.services.reindex import ReindexService

logging.getLogger().setLevel(logging.INFO)


def handler(event, context):
    """Evento: {"start_after": "", "limit": 200}. Invoca repetidamente con 'next' hasta que sea null."""
    svc = ReindexService(get_container())
    return svc.run(
        start_after=event.get("start_after", ""),
        limit=int(event.get("limit", 200)),
        time_left_ms=context.get_remaining_time_in_millis,
    )
```

### 12.4 `src/rag/cli.py`

Prueba local sin desplegar nada en AWS (usa `OBJECT_PROVIDER=local` y `SECRETS_PROVIDER=env`).

```python
from __future__ import annotations

import argparse
import json
import logging
import sys

from rag.core.container import build_container
from rag.services.ingestion import IngestionService
from rag.services.query import QueryService

logging.basicConfig(level=logging.INFO)


def main() -> int:
    p = argparse.ArgumentParser(prog="rag")
    sub = p.add_subparsers(dest="cmd", required=True)
    ing = sub.add_parser("ingest")
    ing.add_argument("path")
    ask = sub.add_parser("ask")
    ask.add_argument("question")
    args = p.parse_args()

    c = build_container()
    if args.cmd == "ingest":
        key = f"{c.settings.docs_prefix}{args.path.split('/')[-1]}"
        with open(args.path, "rb") as fh:
            c.objects.put(key, fh.read())
        print(json.dumps(IngestionService(c).ingest_key(key), indent=2, ensure_ascii=False))
    else:
        print(json.dumps(QueryService(c).ask(args.question), indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
```

Ejemplo:

```bash
cd src
export OBJECT_PROVIDER=local SECRETS_PROVIDER=env
export RAG_CLOUDFLARE='{"account_id":"XXXX","api_token":"YYYY"}'
python -m rag.cli ingest ../mis_docs/manual.txt
python -m rag.cli ask "¿Cuál es el plazo de garantía?"
```

---

## 13. Infraestructura como código (AWS SAM)

### 13.1 `src/requirements.txt`

```
pypdf>=4.0
```

### 13.2 `template.yaml`

```yaml
AWSTemplateFormatVersion: "2010-09-09"
Transform: AWS::Serverless-2016-10-31
Description: RAG hibrido - IA en Cloudflare, resto en AWS (arquitectura por providers)

Parameters:
  Project:
    Type: String
    Default: rag
  CloudflareSecretName:
    Type: String
    Default: rag/cloudflare
  AppSecretName:
    Type: String
    Default: rag/app
    Description: Secreto con {"api_key": "..."}. Vacio = sin API key.
  EmbeddingProvider:
    Type: String
    Default: cloudflare
    AllowedValues: [cloudflare, bedrock]
  LlmProvider:
    Type: String
    Default: cloudflare
    AllowedValues: [cloudflare, bedrock]
  VectorProvider:
    Type: String
    Default: vectorize
    AllowedValues: [vectorize, s3vectors]
  AllowedOrigin:
    Type: String
    Default: "*"
    Description: Origen CORS permitido (usa tu dominio en produccion)

Globals:
  Function:
    Runtime: python3.12
    Architectures: [arm64]
    MemorySize: 512
    CodeUri: src/
    Environment:
      Variables:
        DOCS_BUCKET: !Sub "${Project}-docs-${AWS::AccountId}"
        SECRETS_PROVIDER: aws_secrets_manager
        OBJECT_PROVIDER: s3
        EMBEDDING_PROVIDER: !Ref EmbeddingProvider
        LLM_PROVIDER: !Ref LlmProvider
        VECTOR_PROVIDER: !Ref VectorProvider
        CLOUDFLARE_SECRET_NAME: !Ref CloudflareSecretName
        APP_SECRET_NAME: !Ref AppSecretName
        INDEX_PREFIX: docs
        LOG_LEVEL: INFO

Resources:
  DocsBucket:
    Type: AWS::S3::Bucket
    Properties:
      BucketName: !Sub "${Project}-docs-${AWS::AccountId}"
      PublicAccessBlockConfiguration:
        BlockPublicAcls: true
        BlockPublicPolicy: true
        IgnorePublicAcls: true
        RestrictPublicBuckets: true
      BucketEncryption:
        ServerSideEncryptionConfiguration:
          - ServerSideEncryptionByDefault:
              SSEAlgorithm: AES256

  IngestFunction:
    Type: AWS::Serverless::Function
    Properties:
      FunctionName: !Sub "${Project}-ingest"
      Handler: rag.handlers.ingest.handler
      Timeout: 900
      MemorySize: 1024
      Policies:
        - Statement:
            - Effect: Allow
              Action: [s3:GetObject, s3:PutObject, s3:DeleteObject]
              Resource: !Sub "arn:aws:s3:::${Project}-docs-${AWS::AccountId}/*"
            - Effect: Allow
              Action: [s3:ListBucket]
              Resource: !Sub "arn:aws:s3:::${Project}-docs-${AWS::AccountId}"
            - Effect: Allow
              Action: [secretsmanager:GetSecretValue]
              Resource: !Sub "arn:aws:secretsmanager:${AWS::Region}:${AWS::AccountId}:secret:${CloudflareSecretName}*"
      Events:
        Created:
          Type: S3
          Properties:
            Bucket: !Ref DocsBucket
            Events: s3:ObjectCreated:*
            Filter:
              S3Key:
                Rules:
                  - Name: prefix
                    Value: docs/
        Removed:
          Type: S3
          Properties:
            Bucket: !Ref DocsBucket
            Events: s3:ObjectRemoved:*
            Filter:
              S3Key:
                Rules:
                  - Name: prefix
                    Value: docs/

  ReindexFunction:
    Type: AWS::Serverless::Function
    Properties:
      FunctionName: !Sub "${Project}-reindex"
      Handler: rag.handlers.reindex.handler
      Timeout: 900
      MemorySize: 1024
      Policies:
        - Statement:
            - Effect: Allow
              Action: [s3:GetObject]
              Resource: !Sub "arn:aws:s3:::${Project}-docs-${AWS::AccountId}/chunks/*"
            - Effect: Allow
              Action: [s3:ListBucket]
              Resource: !Sub "arn:aws:s3:::${Project}-docs-${AWS::AccountId}"
            - Effect: Allow
              Action: [secretsmanager:GetSecretValue]
              Resource: !Sub "arn:aws:secretsmanager:${AWS::Region}:${AWS::AccountId}:secret:${CloudflareSecretName}*"

  QueryFunction:
    Type: AWS::Serverless::Function
    Properties:
      FunctionName: !Sub "${Project}-query"
      Handler: rag.handlers.query.handler
      Timeout: 60
      Policies:
        - Statement:
            - Effect: Allow
              Action: [secretsmanager:GetSecretValue]
              Resource:
                - !Sub "arn:aws:secretsmanager:${AWS::Region}:${AWS::AccountId}:secret:${CloudflareSecretName}*"
                - !Sub "arn:aws:secretsmanager:${AWS::Region}:${AWS::AccountId}:secret:${AppSecretName}*"
      Events:
        Query:
          Type: HttpApi
          Properties:
            ApiId: !Ref HttpApi
            Path: /query
            Method: POST

  HttpApi:
    Type: AWS::Serverless::HttpApi
    Properties:
      CorsConfiguration:
        AllowOrigins: [!Ref AllowedOrigin]
        AllowHeaders: [content-type, x-api-key]
        AllowMethods: [POST, OPTIONS]
      DefaultRouteSettings:
        ThrottlingBurstLimit: 10
        ThrottlingRateLimit: 5

Outputs:
  ApiUrl:
    Value: !Sub "https://${HttpApi}.execute-api.${AWS::Region}.amazonaws.com/query"
  DocsBucketName:
    Value: !Ref DocsBucket
```

> **Por qué el filtro de prefijo `docs/`:** la Lambda de ingesta escribe en `chunks/` del mismo bucket. Sin el filtro, cada manifiesto escrito dispararía otra ingesta → **bucle infinito** (y factura). No lo quites.

---

## 14. Setup paso a paso de Cloudflare

```bash
npm i -g wrangler
wrangler login
```

### 14.1 Crear el índice vectorial (opcional, porque el código lo crea solo)

El código llama `ensure_index` y crea el índice automáticamente en la primera ingesta. Si prefieres crearlo manualmente, **usa exactamente el nombre que calculará el contenedor**:

```
docs-cloudflare-cf-baai-bge-m3-1024
```

```bash
npx wrangler vectorize create docs-cloudflare-cf-baai-bge-m3-1024 --dimensions=1024 --metric=cosine
```

### 14.2 Metadata index (solo si vas a filtrar)

Debe crearse **antes** de insertar vectores:

```bash
npx wrangler vectorize create-metadata-index docs-cloudflare-cf-baai-bge-m3-1024 --property-name=source --type=string
```

### 14.3 Verificar modelos disponibles

Comprueba en el catálogo de Workers AI los nombres vigentes de `bge-m3` y del LLM elegido; si cambian, solo actualizas `CF_EMBED_MODEL` / `CF_LLM_MODEL` (y, si cambian las dimensiones, `CF_EMBED_DIMENSIONS`, lo que generará un índice nuevo).

### 14.4 Token

Crea un API Token con permisos de **Workers AI** y **Vectorize: Edit**, limitado a tu cuenta, y guárdalo en Secrets Manager (§7.2).

---

## 15. Despliegue paso a paso en AWS

```bash
# 1. Secretos (una vez)
aws secretsmanager create-secret --name rag/cloudflare \
  --secret-string '{"account_id":"XXXX","api_token":"YYYY"}'
aws secretsmanager create-secret --name rag/app \
  --secret-string "{\"api_key\":\"$(openssl rand -hex 24)\"}"

# 2. Compilar y desplegar
sam build
sam deploy --guided        # nombre de stack: rag-hibrido; región: la elegida

# 3. Subir un documento de prueba (DEBE estar bajo docs/)
aws s3 cp manual.pdf s3://rag-docs-<ACCOUNT_ID>/docs/manual.pdf

# 4. Ver logs de ingesta
sam logs -n IngestFunction --stack-name rag-hibrido --tail

# 5. Probar la consulta
API_KEY=$(aws secretsmanager get-secret-value --secret-id rag/app \
          --query SecretString --output text | python -c "import sys,json;print(json.load(sys.stdin)['api_key'])")

curl -s -X POST "<ApiUrl>" \
  -H "content-type: application/json" -H "x-api-key: $API_KEY" \
  -d '{"pregunta":"¿Qué dice el documento sobre garantías?"}' | jq
```

Respuesta esperada:

```json
{
  "respuesta": "Según el documento, la garantía es de 12 meses [1].",
  "fuentes": [{"n": 1, "fuente": "docs/manual.pdf", "score": 0.78}],
  "timings": {"embed_ms": 140, "search_ms": 90, "llm_ms": 1800}
}
```

---

## 16. Pruebas

### 16.1 `tests/fakes.py`: providers falsos registrados en el registro

```python
from __future__ import annotations

import hashlib
import math

from rag.core.interfaces import EmbeddingProvider, LLMProvider, VectorStore
from rag.core.models import GenerationResult, SearchHit, VectorRecord
from rag.core.registry import register


@register("embedding", "fake")
class FakeEmbeddings(EmbeddingProvider):
    name, model_id, dimensions = "fake", "hash", 16

    @classmethod
    def from_settings(cls, settings, secrets=None):
        return cls()

    def embed_documents(self, texts):
        out = []
        for t in texts:
            h = hashlib.sha256(t.lower().encode()).digest()
            v = [b / 255 for b in h[:16]]
            n = math.sqrt(sum(x * x for x in v))
            out.append([x / n for x in v])
        return out


@register("llm", "fake")
class FakeLLM(LLMProvider):
    name, model_id = "fake", "echo"

    @classmethod
    def from_settings(cls, settings, secrets=None):
        return cls()

    def generate(self, messages, *, temperature=0.2, max_tokens=700):
        return GenerationResult(text="RESPUESTA_FALSA: " + messages[-1].content[:40])


@register("vector", "memory")
class MemoryStore(VectorStore):
    name = "memory"

    def __init__(self):
        super().__init__()
        self.data: dict[str, VectorRecord] = {}

    @classmethod
    def from_settings(cls, settings, secrets=None):
        return cls()

    def ensure_index(self, dimensions, metric="cosine"):
        pass

    def upsert(self, records):
        for r in records:
            self.data[r.id] = r

    def query(self, vector, top_k, filter=None):
        def cos(a, b):
            return sum(x * y for x, y in zip(a, b))
        hits = [SearchHit(r.id, cos(vector, r.values), r.metadata) for r in self.data.values()]
        return sorted(hits, key=lambda h: h.score, reverse=True)[:top_k]

    def delete(self, ids):
        for i in ids:
            self.data.pop(i, None)
```

### 16.2 `tests/test_query_service.py`

```python
import tests.fakes  # noqa: F401  (registra los providers falsos)
from rag.core.container import build_container
from rag.core.settings import Settings
from rag.services.ingestion import IngestionService
from rag.services.query import QueryService


def make(tmp_path):
    env = {
        "SECRETS_PROVIDER": "env", "OBJECT_PROVIDER": "local", "LOCAL_STORE_DIR": str(tmp_path),
        "EMBEDDING_PROVIDER": "fake", "LLM_PROVIDER": "fake", "VECTOR_PROVIDER": "memory",
        "CHUNK_SIZE": "200", "CHUNK_OVERLAP": "20",
    }
    return build_container(Settings.from_env(env))


def test_ingest_and_ask(tmp_path):
    c = make(tmp_path)
    c.objects.put("docs/a.txt", "La garantía del producto es de doce meses. " * 20)
    out = IngestionService(c).ingest_key("docs/a.txt")
    assert out["chunks"] > 1

    res = QueryService(c).ask("¿Cuánto dura la garantía?")
    assert res["fuentes"] and res["respuesta"].startswith("RESPUESTA_FALSA")


def test_reingest_removes_stale_chunks(tmp_path):
    c = make(tmp_path)
    svc = IngestionService(c)
    c.objects.put("docs/a.txt", "x " * 1000)
    svc.ingest_key("docs/a.txt")
    before = len(c.vectors.data)
    c.objects.put("docs/a.txt", "x " * 100)          # el documento se encoge
    svc.ingest_key("docs/a.txt")
    assert len(c.vectors.data) < before


def test_index_name_includes_fingerprint(tmp_path):
    c = make(tmp_path)
    assert c.index_name == "docs-fake-hash-16"
```

Ejecuta con:

```bash
cd src && pip install pytest && PYTHONPATH=.:.. pytest ../tests -q
```

### 16.3 Evaluación de calidad: `eval/golden.jsonl` y `eval/run_eval.py`

Set de referencia (5-30 preguntas reales con la fuente esperada):

```jsonl
{"pregunta": "¿Cuál es el plazo de garantía?", "fuente_esperada": "docs/manual.pdf", "palabras_clave": ["12 meses", "garantía"]}
{"pregunta": "¿Cómo solicito un reembolso?", "fuente_esperada": "docs/politicas.pdf", "palabras_clave": ["reembolso", "30 días"]}
```

```python
import json
import sys

from rag.core.container import build_container
from rag.services.query import QueryService

svc = QueryService(build_container())
ok_source = ok_kw = total = 0
for line in open(sys.argv[1] if len(sys.argv) > 1 else "eval/golden.jsonl", encoding="utf-8"):
    case = json.loads(line)
    total += 1
    res = svc.ask(case["pregunta"])
    sources = {f["fuente"] for f in res["fuentes"]}
    hit_src = case["fuente_esperada"] in sources
    hit_kw = all(k.lower() in res["respuesta"].lower() for k in case["palabras_clave"])
    ok_source += hit_src
    ok_kw += hit_kw
    print(f"{'OK ' if hit_src and hit_kw else 'FAIL'} | src={hit_src} kw={hit_kw} | {case['pregunta']}")
print(f"\nRecuperación correcta: {ok_source}/{total} | Respuesta con palabras clave: {ok_kw}/{total}")
```

Se ejecuta **antes y después** de cada migración (§17) y comparas los números.

---

## 17. Migración a Amazon Bedrock (runbook)

### 17.1 Qué cambia según lo que migres

| Quiero migrar... | Cambio de config | ¿Re-embebir? | ¿Reindexar? | Riesgo |
|---|---|---|---|---|
| Solo el **LLM** | `LLM_PROVIDER=bedrock`, `BEDROCK_LLM_MODEL_ID=...` | No | No | Bajo: cambia el estilo de respuesta |
| **Embeddings** | `EMBEDDING_PROVIDER=bedrock`, `BEDROCK_EMBED_*` | **Sí** | **Sí** (índice nuevo por fingerprint) | Medio: cambia la calidad de recuperación y los scores |
| Solo la **base vectorial** | `VECTOR_PROVIDER=s3vectors`, `S3VECTORS_BUCKET` | Sí (se re-embebe desde chunks) | **Sí** | Medio |
| Todo | Los tres anteriores | Sí | Sí | Hazlo por etapas |

> **Orden recomendado (de menor a mayor riesgo):** 1) LLM → 2) base vectorial → 3) embeddings. O bien embeddings + vectores juntos en una sola operación de reindex.

### 17.2 Prerrequisitos en AWS

1. **Región:** elige una región donde estén disponibles los modelos y S3 Vectors que necesitas.
2. **Acceso a modelos:** en la consola de Bedrock, revisa el *Model catalog* y habilita los modelos (algunos, como los de Anthropic, pueden pedir un formulario de caso de uso).
3. **Inference profiles:** algunos modelos solo se invocan mediante un *inference profile* entre regiones (ID con prefijo, ej. `us.amazon.nova-lite-v1:0`). Usa ese ID en `BEDROCK_LLM_MODEL_ID` si el ID simple falla.
4. **Cuotas:** revisa las cuotas de invocaciones por minuto/tokens de tus modelos; el reindex de muchos chunks puede toparse con *throttling* (el provider marca esos errores como `retryable`).
5. **Vector bucket de S3 Vectors:**

```bash
aws s3vectors create-vector-bucket --vector-bucket-name rag-vectors-<ACCOUNT_ID> --region us-east-1
```

El índice lo crea el código automáticamente (`ensure_index`).

### 17.3 Permisos IAM adicionales

Agrega estos *statements* a las funciones correspondientes en `template.yaml`:

**Para Bedrock (ingesta, reindex y consulta):**

```yaml
- Effect: Allow
  Action: [bedrock:InvokeModel]          # Converse e InvokeModel usan este permiso
  Resource:
    - !Sub "arn:aws:bedrock:${AWS::Region}::foundation-model/amazon.titan-embed-text-v2:0"
    - !Sub "arn:aws:bedrock:${AWS::Region}::foundation-model/amazon.nova-lite-v1:0"
    # Si usas inference profiles, añade también su ARN y los foundation-model de las regiones del perfil:
    # - !Sub "arn:aws:bedrock:${AWS::Region}:${AWS::AccountId}:inference-profile/us.amazon.nova-lite-v1:0"
```

**Para S3 Vectors:**

```yaml
- Effect: Allow
  Action:
    - s3vectors:CreateIndex
    - s3vectors:GetIndex
    - s3vectors:PutVectors
    - s3vectors:GetVectors      # necesario para devolver metadata en queries
    - s3vectors:QueryVectors
    - s3vectors:DeleteVectors
  Resource:
    - !Sub "arn:aws:s3vectors:${AWS::Region}:${AWS::AccountId}:bucket/rag-vectors-${AWS::AccountId}"
    - !Sub "arn:aws:s3vectors:${AWS::Region}:${AWS::AccountId}:bucket/rag-vectors-${AWS::AccountId}/index/*"
```

Y la variable `S3VECTORS_BUCKET` en `Globals.Function.Environment.Variables`. La consulta ya **no necesita** acceso al secreto de Cloudflare si migras todo (puedes retirarlo).

### 17.4 Procedimiento: migrar solo el LLM

1. Habilita el modelo en Bedrock y prueba con la consola.
2. Despliega con `--parameter-overrides LlmProvider=bedrock` y define `BEDROCK_LLM_MODEL_ID`.
3. Ejecuta `eval/run_eval.py` y compara con la línea base.
4. Rollback: `LlmProvider=cloudflare`.

### 17.5 Procedimiento: migrar embeddings y/o base vectorial (blue/green)

1. **Línea base:** ejecuta `eval/run_eval.py` con la config actual y guarda el resultado.
2. **Prepara el entorno verde:** crea una copia de `ReindexFunction` (o despliega otro stack) con las variables nuevas:
   `EMBEDDING_PROVIDER=bedrock`, `VECTOR_PROVIDER=s3vectors`, `S3VECTORS_BUCKET=...`, más los permisos de §17.3.
   El nombre del índice nuevo se deriva solo, y será distinto: `docs-bedrock-amazon-titan-embed-text-v2-0-1024`.
3. **Reindexa** invocando la Lambda en bucle hasta que `next` sea `null`:

```bash
START=""
while true; do
  OUT=$(aws lambda invoke --function-name rag-reindex \
        --cli-binary-format raw-in-base64-out \
        --payload "{\"start_after\":\"$START\",\"limit\":200}" /dev/stdout | head -n1)
  echo "$OUT"
  START=$(echo "$OUT" | python -c "import sys,json;print(json.load(sys.stdin)['next'] or '')")
  [ -z "$START" ] && break
done
```

4. **Valida:** ejecuta `eval/run_eval.py` apuntando al entorno verde (mismas variables, en local o con una Lambda de consulta de prueba). Recalibra `MIN_SCORE` y `TOP_K` si hace falta.
5. **Conmuta:** actualiza las variables de `QueryFunction` e `IngestFunction` a la nueva configuración y despliega. Desde ese momento las nuevas ingestas escriben en el índice nuevo.
6. **Mantén el índice viejo** (Vectorize) unos días como respaldo. Rollback = volver a las variables anteriores.
7. **Limpieza:** elimina el índice viejo y el secreto de Cloudflare si ya no lo usas.

> **Documentos nuevos durante la migración:** si se suben documentos entre el paso 3 y el 5, quedan solo en el índice viejo. Soluciones: congelar subidas durante la ventana, o volver a ejecutar el reindex justo antes de conmutar (es idempotente).

### 17.6 Lo que NO debes hacer

- **No mezcles** vectores de dos modelos de embeddings en un mismo índice, ni siquiera "si las dimensiones coinciden": el espacio vectorial es distinto y los resultados serían basura silenciosa.
- **No compares scores** entre modelos/proveedores sin recalibrar.
- **No cambies `CHUNK_SIZE`/`CHUNK_OVERLAP`** sin reingestar los documentos originales (el reindex usa los chunks ya guardados, con el tamaño anterior).

---

## 18. Cómo agregar un provider nuevo

Ejemplo: un LLM **compatible con la API de OpenAI** (sirve para OpenAI, Groq, Together, vLLM, Ollama, etc.).

### 18.1 Crear la clase `src/rag/providers/openai_compat.py`

```python
from __future__ import annotations

import json
import urllib.request
from typing import Sequence

from rag.core.errors import ProviderError
from rag.core.interfaces import LLMProvider
from rag.core.models import ChatMessage, GenerationResult
from rag.core.settings import Settings


class OpenAICompatLLM(LLMProvider):
    name = "openai_compat"

    def __init__(self, base_url: str, api_key: str, model_id: str):
        self.base_url, self._key, self.model_id = base_url.rstrip("/"), api_key, model_id

    @classmethod
    def from_settings(cls, settings: Settings, secrets) -> "OpenAICompatLLM":
        creds = secrets.get_json(settings.require("OPENAI_COMPAT_SECRET_NAME"))
        return cls(settings.require("OPENAI_COMPAT_BASE_URL"), creds["api_key"],
                   settings.require("OPENAI_COMPAT_MODEL"))

    def generate(self, messages: Sequence[ChatMessage], *, temperature: float = 0.2,
                 max_tokens: int = 700) -> GenerationResult:
        body = json.dumps({
            "model": self.model_id, "temperature": temperature, "max_tokens": max_tokens,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
        }).encode()
        req = urllib.request.Request(
            f"{self.base_url}/chat/completions", data=body, method="POST",
            headers={"Authorization": f"Bearer {self._key}", "Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                data = json.loads(r.read())
        except Exception as exc:
            raise ProviderError(f"OpenAI-compat: {exc}", retryable=True) from exc
        return GenerationResult(text=data["choices"][0]["message"]["content"], usage=data.get("usage"))
```

### 18.2 Registrarlo (una línea)

En `registry.py`, dentro de `BUILTIN["llm"]`:

```python
"openai_compat": "rag.providers.openai_compat:OpenAICompatLLM",
```

### 18.3 Activarlo

```
LLM_PROVIDER=openai_compat
OPENAI_COMPAT_BASE_URL=https://api.ejemplo.com/v1
OPENAI_COMPAT_MODEL=nombre-del-modelo
OPENAI_COMPAT_SECRET_NAME=rag/openai
```

**Cero cambios** en `QueryService`, handlers ni infraestructura (salvo el nuevo secreto y su permiso IAM).

### 18.4 Checklist para cualquier provider nuevo

- [ ] Implementa la interfaz completa (`EmbeddingProvider`, `LLMProvider` o `VectorStore`).
- [ ] Expone `from_settings(cls, settings, secrets)`.
- [ ] Traduce errores del SDK a `ProviderError` con `retryable` correcto.
- [ ] `VectorStore`: normaliza `score` (mayor = mejor) y respeta límites de ID/metadata.
- [ ] `EmbeddingProvider`: define `name`, `model_id`, `dimensions`, `max_batch_size` y, si aplica, distingue `embed_query` de `embed_documents`.
- [ ] Registrado en `BUILTIN` (o con `@register` para plugins/tests).
- [ ] Probado con un test que use el provider contra la suite de servicios.

---

## 19. Seguridad

| Tema | Práctica |
|---|---|
| Secretos | Token de Cloudflare solo en Secrets Manager; nunca en variables de entorno ni en Git |
| Mínimo privilegio | Cada Lambda con su propio rol: la consulta no escribe en S3 ni necesita `chunks/` |
| Token de Cloudflare | Alcance limitado a tu cuenta y solo Workers AI + Vectorize; rótalo periódicamente |
| Endpoint público | API key (`x-api-key`) + *throttling* en HTTP API. Para producción: Cognito/JWT authorizer o WAF |
| CORS | Cambia `AllowedOrigin` de `*` a tu dominio |
| Entrada | Límite de 2000 caracteres en la pregunta y `top_k` ≤ 10 (control de costos y abuso) |
| Prompt injection | El contexto puede contener instrucciones maliciosas: el *system prompt* indica responder solo con el contexto; no des al LLM herramientas ni acceso a datos sensibles; trata las respuestas como no confiables |
| Datos sensibles | Los fragmentos y preguntas **salen de AWS hacia Cloudflare** mientras uses Workers AI/Vectorize: revisa que tu política de datos y contratos lo permitan; tras migrar a Bedrock, todo queda dentro de AWS |
| S3 | Bloqueo de acceso público, cifrado en reposo, versionado opcional |
| Logs | No registres el texto completo de preguntas ni contextos si contienen datos personales |
| Control de acceso a documentos | Este diseño es de un solo *tenant*. Si distintos usuarios ven distintos documentos, añade metadata (`tenant_id`, `acl`) y filtra en `query(filter=...)` |

---

## 20. Observabilidad, costos y límites

### 20.1 Observabilidad

- Los servicios ya registran proveedores usados y latencias por etapa (`embed_ms`, `search_ms`, `llm_ms`) en CloudWatch Logs.
- Crea **métricas por filtro de logs** o usa CloudWatch Logs Insights, por ejemplo:

```
fields @timestamp, @message
| filter @message like /query ok/
| parse @message "timings={*}" as t
| sort @timestamp desc
| limit 50
```

- Alarmas sugeridas: errores de Lambda > 0 en 5 min, duración p95 de consulta > 20 s, *throttles*, y respuestas 502.

### 20.2 Costos (qué vigilar)

| Concepto | Dónde | Comentario |
|---|---|---|
| Inferencia (embeddings y LLM) | Cloudflare hoy / Bedrock mañana | Es el costo principal; cada pregunta = 1 embedding + 1 generación |
| Almacenamiento y consultas vectoriales | Vectorize / S3 Vectors | Depende de cantidad de vectores y dimensiones |
| Lambda + API Gateway | AWS | Muy bajo a escala pequeña/media |
| S3, Secrets Manager, CloudWatch | AWS | Secrets Manager cobra por secreto/mes; los logs crecen con el tráfico |
| Transferencia | AWS → Cloudflare | Mínima (texto), pero existe |

Revisa los precios y las capas gratuitas vigentes de cada servicio antes de dimensionar.

### 20.3 Límites a tener presentes

| Límite | Efecto | Mitigación |
|---|---|---|
| Timeout de Lambda (15 min) | Documentos enormes no terminan | Dividir documentos, o mover la ingesta a SQS + Step Functions |
| ID de vector ≤ 64 bytes (Vectorize) | IDs largos fallan | Ya resuelto con hash de 16 hex + índice |
| Metadata por vector (~10 KiB en Vectorize) | Chunks grandes no caben | `MAX_TEXT_BYTES` y `CHUNK_SIZE` moderados |
| Escrituras asíncronas en Vectorize | Un documento recién subido tarda unos segundos en ser consultable | Normal; no es un error |
| Throttling del LLM/embeddings | Errores 429 | Reintentos con backoff ya implementados en Cloudflare; en Bedrock, solicita aumento de cuotas |
| Tamaño máximo de payload de Lambda | 6 MB síncrono | No aplica a S3 → Lambda (se lee el objeto desde S3) |

### 20.4 Latencia

Cada consulta cruza de AWS a Cloudflare **tres veces** (embedding, búsqueda, LLM), cada una con su RTT. Si se vuelve un problema mientras uses Cloudflare, una optimización posible es un Worker delgado en Cloudflare que haga las tres operaciones con *bindings* y una sola llamada desde Lambda; implementarlo sería **un provider nuevo de alto nivel**, sin tocar el resto. Tras migrar a Bedrock + S3 Vectors todo ocurre dentro de AWS y la latencia de red baja.

---

## 21. Troubleshooting

| Síntoma | Causa probable | Solución |
|---|---|---|
| `ConfigError: Provider 'x' no existe` | Typo en la variable | Valores válidos en §4 |
| `El secreto 'rag/cloudflare' debe contener account_id y api_token` | JSON del secreto mal formado | Recrea el secreto (§7.2) |
| `Cloudflare HTTP 401/403` | Token inválido o sin permisos | Verifica permisos Workers AI + Vectorize y que el token sea de la cuenta correcta |
| `Cloudflare HTTP 404` en `/ai/run/...` | Nombre de modelo incorrecto o retirado | Revisa el catálogo de Workers AI |
| `El índice ... tiene N dimensiones` | Cambiaste de modelo con el mismo `INDEX_NAME` fijo | Quita `INDEX_NAME` (deja que se derive) o usa uno nuevo |
| Consultas sin resultados tras ingestar | Escritura asíncrona de Vectorize | Espera unos segundos; revisa logs de ingesta |
| Respuesta "No encontré información" siempre | `MIN_SCORE` demasiado alto o chunks sin texto | Baja `MIN_SCORE`; confirma `STORE_TEXT_IN_VECTOR=true` |
| La Lambda de ingesta se invoca sin parar | Falta el filtro de prefijo en el trigger | Confirma que el trigger filtra `docs/` (§13) |
| `AccessDeniedException` en Bedrock | Falta permiso IAM o acceso al modelo | §17.2 y §17.3 |
| `ValidationException: on-demand throughput isn't supported` | El modelo requiere *inference profile* | Usa el ID con prefijo (ej. `us.amazon.nova-lite-v1:0`) y el ARN del perfil en IAM |
| `ThrottlingException` en reindex | Cuotas de Bedrock | Reduce el lote (`limit`), reintenta, solicita aumento de cuota |
| PDF devuelve texto vacío | PDF escaneado | Añade OCR (§11.2) |
| `ImportError: pypdf` | No se empaquetó la dependencia | Verifica `src/requirements.txt` y `sam build` |
| S3 Vectors: `AccessDenied` al consultar con metadata | Falta `s3vectors:GetVectors` | Añádelo al rol de la consulta |
| `ensure_index` de S3 Vectors falla por métrica | Se usó `dotproduct` | Usa `cosine` o `euclidean` |

---

## 22. Checklist final y roadmap

### 22.1 Checklist de puesta en marcha

- [ ] Cuenta de Cloudflare con Account ID y API Token (Workers AI + Vectorize).
- [ ] Secretos `rag/cloudflare` (y `rag/app`) creados en Secrets Manager.
- [ ] Repositorio con la estructura de §5 y tests en verde con providers falsos (§16).
- [ ] `sam build && sam deploy --guided` completado; `ApiUrl` anotado.
- [ ] Documento de prueba subido a `docs/` y ingesta verificada en logs.
- [ ] Consulta de prueba con `curl` correcta (con `x-api-key`).
- [ ] `AllowedOrigin` restringido a tu dominio.
- [ ] Set de evaluación (`eval/golden.jsonl`) creado y línea base guardada.
- [ ] Alarmas de CloudWatch configuradas.

### 22.2 Checklist previo a migrar a Bedrock

- [ ] Acceso a modelos de Bedrock concedido y probado en consola.
- [ ] Región y cuotas confirmadas.
- [ ] Vector bucket de S3 Vectors creado (si aplica).
- [ ] Permisos IAM añadidos (§17.3).
- [ ] Reindex ejecutado en el entorno verde y evaluación comparada con la línea base.
- [ ] `MIN_SCORE` y `TOP_K` recalibrados.
- [ ] Plan de rollback (variables anteriores guardadas) y índice viejo conservado unos días.

### 22.3 Roadmap de extensiones (todas encajan como providers o servicios nuevos)

1. **Streaming de respuestas** (`LLMProvider.stream`) con Function URL en modo *response streaming*.
2. **Re-ranking:** un puerto `Reranker` (Cohere Rerank en Bedrock u otro) entre `VectorStore.query` y el LLM.
3. **Búsqueda híbrida** (BM25 + vectores) con OpenSearch Serverless como nuevo `VectorStore`.
4. **Cola de ingesta** con SQS + *dead-letter queue* para reintentos robustos y control de concurrencia.
5. **Multi-tenant** con filtros de metadata y autorización por JWT.
6. **Caché de embeddings de consultas** (DynamoDB) para preguntas repetidas.
7. **Chunking semántico/jerárquico** como nueva implementación de un puerto `Chunker`.
8. **Extractor OCR** (Textract u otro) como puerto `TextExtractor`.
9. **Memoria de conversación** (historial en DynamoDB y reescritura de la pregunta antes de buscar).
10. **Evaluación automática en CI** ejecutando `eval/run_eval.py` en cada cambio de modelo o prompt.

---

### Resumen de la idea central

> La lógica de negocio solo habla con **interfaces**. Cada interfaz se resuelve por **configuración** a un **adaptador** (Cloudflare hoy, Bedrock/S3 Vectors mañana). Los **chunks viven en S3** como fuente de verdad, así que cambiar embeddings o base vectorial es un **reindex**, no una reconstrucción. Migrar a Bedrock se reduce a: **habilitar permisos → reindexar → cambiar variables → validar con el set de evaluación**.
