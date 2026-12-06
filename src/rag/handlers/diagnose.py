"""Read-only connection diagnostic; never creates databases or tables."""
from __future__ import annotations

import logging
import socket

from rag.core import registry
from rag.core.settings import Settings
from rag.providers.postgres_vector import PgVectorStore

log = logging.getLogger(__name__)


def handler(event, context):
    settings = Settings.from_env()
    out: dict = {}
    store = None
    try:
        host = settings.require("PG_HOST")
        port = int(settings.get("PG_PORT", "5432"))
        out.update(host=host, port=port)
        out["dns"] = sorted({a[4][0] for a in socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)})
    except Exception as exc:
        log.error("Database diagnostic configuration/DNS failed (%s)", type(exc).__name__)
        return {**out, "status": "DNS_ERROR"}
    try:
        with socket.create_connection((host, port), timeout=5):
            pass
    except OSError as exc:
        log.error("Database TCP connection failed (%s)", type(exc).__name__)
        return {**out, "status": "TCP_ERROR"}
    try:
        secrets = registry.create("secrets", settings.secrets_provider, settings)
        store = PgVectorStore.from_settings(settings, secrets)
        store.check_health()
        return {**out, "status": "AUTH_OK", "database": store.dbname}
    except Exception as exc:
        log.error("Database authentication diagnostic failed (%s)", type(exc).__name__)
        return {**out, "status": "AUTH_ERROR"}
    finally:
        if store is not None:
            store.close()
