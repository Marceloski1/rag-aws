import json
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

from rag.handlers.diagnose import handler


def test_diagnostic_is_read_only_and_uses_configured_database(monkeypatch):
    import psycopg
    import socket
    config = {
        "APP_ENV": "production", "SECRETS_PROVIDER": "env", "PG_HOST": "db.test",
        "PG_PORT": "5432", "PG_DATABASE": "rag_target", "PG_USER": "db_owner",
        "PG_PASSWORD": "test-password", "PG_SECRET_NAME": "test/database",
        "TEST_DATABASE": json.dumps({"username": "db_owner", "password": "test-password"}),
    }
    for key, value in config.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setattr(socket, "getaddrinfo", lambda *args, **kwargs: [(None, None, None, None, ("127.0.0.1", 5432))])
    monkeypatch.setattr(socket, "create_connection", lambda *args, **kwargs: MagicMock())
    client = SimpleNamespace(get_secret_value=lambda **kwargs: {"SecretString": config["TEST_DATABASE"]})
    monkeypatch.setitem(sys.modules, "boto3", SimpleNamespace(client=lambda service: client))
    conn = MagicMock()
    conn.closed = False
    conn.__enter__.return_value = conn
    connect = MagicMock(return_value=conn)
    monkeypatch.setattr(psycopg, "connect", connect)
    result = handler({}, None)
    statements = [args[0] for args, kwargs in conn.cursor.return_value.__enter__.return_value.execute.call_args_list]
    assert result["status"] == "AUTH_OK"
    assert connect.call_args.kwargs["dbname"] == "rag_target"
    assert statements == ["SELECT 1"]
    assert "created" not in result
