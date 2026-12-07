from __future__ import annotations

import logging
import os
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from rag.api.routes import router
from rag.core.settings import Settings

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("rag.api")

app = FastAPI(
    title="RAG Híbrido API",
    description="API REST para consumo desde Frontend (Next.js, React, etc.) del sistema RAG",
    version="0.1.0",
    docs_url="/docs",
    redoc_url="/redoc",
    swagger_ui_parameters={"persistAuthorization": True},
)

# Configurar CORS para permitir comunicación con el frontend
cors_settings = Settings.from_env()
allowed_origins_env = cors_settings.get("ALLOWED_ORIGIN", "*")
allowed_origins = [o.strip() for o in allowed_origins_env.split(",") if o.strip()]
if cors_settings.app_env.lower() != "development" and "*" in allowed_origins:
    allowed_origins = []

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=bool(allowed_origins) and "*" not in allowed_origins,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(router)


def serve():
    """Función de entrada para ejecutar `uv run rag-api`."""
    import uvicorn

    port = int(os.environ.get("API_PORT", "8000"))
    host = os.environ.get("API_HOST", "0.0.0.0")
    log.info(f"Iniciando servidor RAG en http://{host}:{port} (Docs en http://localhost:{port}/docs)")
    uvicorn.run("rag.api.app:app", host=host, port=port, reload=True)


if __name__ == "__main__":
    serve()
