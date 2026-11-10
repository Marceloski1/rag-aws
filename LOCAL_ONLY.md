# Ejecución 100 % local (sin AWS ni Cloudflare)

## Estado actual

La implementación del núcleo y los adaptadores AWS/Cloudflare está completa y los tests pasan con los **providers falsos** (`tests/fakes.py`). Esto permite validar la lógica de negocio (ingesta, consulta, reindex) sin red ni credenciales, pero no da respuestas de IA reales.

## Qué falta para funcionar sin servicios externos

| Componente | Qué se necesita | Por qué |
|---|---|---|
| **Embeddings locales** | Un `EmbeddingProvider` que use un modelo en máquina (ej. `sentence-transformers`, `ollama` embeddings, `transformers`) | Hoy `cloudflare` llama a Workers AI y `bedrock` llama a Bedrock. Sin uno local no hay vectores reales. |
| **LLM local** | Un `LLMProvider` que use un modelo local (ej. `llama-cpp-python`, `transformers`, cliente de Ollama) | Hoy `cloudflare` llama a Workers AI y `bedrock` llama a Converse API. Sin uno local no hay generación de respuestas. |
| **VectorStore persistente en disco** | Un `VectorStore` que guarde/indexe vectores en archivos locales (JSON, SQLite, FAISS, ChromaDB) | Hoy `vectorize` llama a Cloudflare Vectorize y `s3vectors` llama a S3 Vectors. Sin uno local los vectores no persisten entre reinicios. |
| **Script de desarrollo unificado** | Un comando tipo `uv run dev` que configure `OBJECT_PROVIDER=local`, `SECRETS_PROVIDER=env`, `EMBEDDING_PROVIDER=local`, `LLM_PROVIDER=local`, `VECTOR_PROVIDER=local` | Permite probar todo el flujo localmente con un solo comando, sin tocar AWS ni Cloudflare. |

## Cómo agregar un provider local (plantilla)

Crear `src/rag/providers/local/{embeddings.py, llm.py, vector_store.py}` siguiendo las interfaces de `src/rag/core/interfaces.py`, registrar en `registry.py` (`BUILTIN`) y exponer `from_settings(cls, settings, secrets)`.

Ejemplo de registro para un proveedor local:

```python
# registry.py
BUILTIN["embedding"]["local"] = "rag.providers.local.embeddings:LocalEmbeddings"
BUILTIN["llm"]["local"] = "rag.providers.local.llm:LocalLLM"
BUILTIN["vector"]["local"] = "rag.providers.local.vector_store:LocalVectorStore"
```

Luego activar con variables de entorno:

```
EMBEDDING_PROVIDER=local
LLM_PROVIDER=local
VECTOR_PROVIDER=local
OBJECT_PROVIDER=local
SECRETS_PROVIDER=env
```

## Orden sugerido de implementación

1. `LocalEmbeddings` + `LocalLLM` (modelos en máquina).
2. `LocalVectorStore` persistente en disco.
3. Script `uv run dev` para levantar todo sin red.
4. Tests de integración end-to-end con proveedores locales reales.
