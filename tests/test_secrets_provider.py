import sys
from types import SimpleNamespace

sys.modules.setdefault("boto3", SimpleNamespace(client=lambda *args, **kwargs: None))

from rag.providers.aws.secrets import SecretsManagerSecrets


def _provider(secret_string, monkeypatch):
    client = SimpleNamespace(get_secret_value=lambda **kwargs: {"SecretString": secret_string})
    stub = sys.modules["boto3"]
    monkeypatch.setattr(stub, "client", lambda service, region_name=None: client, raising=False)
    return SecretsManagerSecrets("us-east-2")


def test_json_secret_is_returned_as_dict(monkeypatch):
    provider = _provider('{"database_url": "postgresql://u:p@host.example/db"}', monkeypatch)
    assert provider.get_json("rag/neon")["database_url"].endswith("/db")


def test_plain_text_url_secret_becomes_database_url(monkeypatch):
    provider = _provider("postgresql://u:p@host.example/db?sslmode=require", monkeypatch)
    assert provider.get_json("rag/neon") == {"database_url": "postgresql://u:p@host.example/db?sslmode=require"}


def test_key_assignment_secret_becomes_database_url(monkeypatch):
    provider = _provider("database_url=postgresql://u:p@host.example/db", monkeypatch)
    assert provider.get_json("rag/neon") == {"database_url": "postgresql://u:p@host.example/db"}
