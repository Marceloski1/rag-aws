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
        return True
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
