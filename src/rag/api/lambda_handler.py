"""Handler de AWS Lambda para servir la FastAPI con Mangum."""
from __future__ import annotations

from rag.api.app import app

try:
    from mangum import Mangum

    handler = Mangum(app, lifespan="off")
except ImportError:
    # Si mangum no está disponible (entorno local), no falla
    handler = None  # type: ignore
