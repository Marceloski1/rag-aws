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
        raise ProviderError("Reintentos agotados", retryable=True)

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
