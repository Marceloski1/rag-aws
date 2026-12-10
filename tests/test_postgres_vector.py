import json
from unittest.mock import MagicMock, call

import pytest
from rag.core import registry
from rag.core.errors import ConfigError
from rag.core.models import VectorRecord
from rag.core.settings import Settings
from rag.providers.postgres_vector import PgVectorStore


def _create_mock_conn(mock_cursor=None):
    if mock_cursor is None:
        mock_cursor = MagicMock()
    mock_conn = MagicMock()
    mock_conn.closed = False
    mock_conn.cursor.return_value.__enter__.return_value = mock_cursor
    return mock_conn, mock_cursor


def test_pgvector_from_settings():
    settings = Settings.from_env({
        "PG_HOST": "db.example.com",
        "PG_PORT": "5433",
        "PG_DATABASE": "mydb",
        "PG_USER": "myuser",
        "PG_PASSWORD": "mypassword",
        "PG_SSLMODE": "require",
        "PG_TABLE": "custom_vectors",
    })
    store = PgVectorStore.from_settings(settings)
    assert store.host == "db.example.com"
    assert store.port == 5433
    assert store.dbname == "mydb"
    assert store.user == "myuser"
    assert store.password == "mypassword"
    assert store.sslmode == "require"
    assert store.table == "custom_vectors"


def test_pgvector_invalid_table_name():
    with pytest.raises(ConfigError):
        PgVectorStore(table="rag_vectors; DROP TABLE users;--")


def test_pgvector_ensure_index():
    mock_conn, mock_cursor = _create_mock_conn()
    mock_cursor.fetchone.return_value = None

    store = PgVectorStore(conn=mock_conn)
    store.bind("my-index")
    store.ensure_index(dimensions=1024, metric="cosine")

    executed_sqls = [c[0][0] for c in mock_cursor.execute.call_args_list]
    assert any("CREATE EXTENSION IF NOT EXISTS vector" in sql for sql in executed_sqls)
    assert any("CREATE TABLE IF NOT EXISTS rag_vectors" in sql for sql in executed_sqls)
    assert any("vector(1024)" in sql for sql in executed_sqls)
    assert any("idx_rag_vectors_index_name" in sql for sql in executed_sqls)
    assert any("idx_rag_vectors_hnsw_cosine" in sql for sql in executed_sqls)


def test_pgvector_ensure_index_dimension_mismatch():
    mock_conn, mock_cursor = _create_mock_conn()
    mock_cursor.fetchone.return_value = (768,)

    store = PgVectorStore(conn=mock_conn)
    store.bind("my-index")
    with pytest.raises(ConfigError) as exc_info:
        store.ensure_index(dimensions=1024)
    assert "768 dimensiones" in str(exc_info.value)


def test_pgvector_upsert():
    mock_conn, mock_cursor = _create_mock_conn()

    store = PgVectorStore(conn=mock_conn)
    store.bind("test-index")
    records = [
        VectorRecord(id="rec-1", values=[0.1, 0.2], metadata={"text": "hello"}),
        VectorRecord(id="rec-2", values=[0.3, 0.4], metadata={"text": "world"}),
    ]
    store.upsert(records)

    mock_cursor.executemany.assert_called_once()
    sql, params = mock_cursor.executemany.call_args[0]
    assert "INSERT INTO rag_vectors" in sql
    assert "ON CONFLICT (index_name, id) DO UPDATE" in sql
    assert len(params) == 2
    assert params[0][0] == "rec-1"
    assert params[0][1] == "test-index"
    assert params[0][2] == json.dumps([0.1, 0.2])
    assert json.loads(params[0][3]) == {"text": "hello"}


def test_pgvector_query():
    mock_cursor = MagicMock()
    mock_cursor.fetchall.return_value = [
        ("rec-1", 0.95, {"text": "sample text", "source": "doc.pdf"}),
        ("rec-2", 0.85, json.dumps({"text": "sample text 2"})),
    ]
    mock_conn, _ = _create_mock_conn(mock_cursor)

    store = PgVectorStore(conn=mock_conn)
    store.bind("test-index")
    hits = store.query(vector=[0.1, 0.2], top_k=2)

    assert len(hits) == 2
    assert hits[0].id == "rec-1"
    assert hits[0].score == 0.95
    assert hits[0].text == "sample text"
    assert hits[1].id == "rec-2"
    assert hits[1].text == "sample text 2"

    sql, params = mock_cursor.execute.call_args[0]
    assert "WHERE index_name = %s" in sql
    assert "ORDER BY embedding <=> %s::vector" in sql
    assert "LIMIT %s" in sql
    assert params == [json.dumps([0.1, 0.2]), "test-index", json.dumps([0.1, 0.2]), 2]


def test_pgvector_query_with_filter():
    mock_cursor = MagicMock()
    mock_cursor.fetchall.return_value = []
    mock_conn, _ = _create_mock_conn(mock_cursor)

    store = PgVectorStore(conn=mock_conn)
    store.bind("test-index")
    store.query(vector=[0.1, 0.2], top_k=5, filter={"source": "test.txt"})

    sql, params = mock_cursor.execute.call_args[0]
    assert "metadata @> %s::jsonb" in sql
    assert json.dumps({"source": "test.txt"}) in params


def test_pgvector_delete():
    mock_conn, mock_cursor = _create_mock_conn()

    store = PgVectorStore(conn=mock_conn)
    store.bind("test-index")
    store.delete(["rec-1", "rec-2"])

    mock_cursor.execute.assert_called_once()
    sql, params = mock_cursor.execute.call_args[0]
    assert "DELETE FROM rag_vectors WHERE index_name = %s AND id = ANY(%s)" in sql
    assert params == ("test-index", ["rec-1", "rec-2"])


def test_registry_creates_pgvector():
    settings = Settings.from_env({"VECTOR_PROVIDER": "pgvector"})
    store = registry.create("vector", "pgvector", settings)
    assert isinstance(store, PgVectorStore)


def test_pgvector_uses_configured_secret_username_and_password():
    secrets = MagicMock()
    secrets.get_json.return_value = {"username": "neon_owner", "password": "secret-password"}
    store = PgVectorStore.from_settings(Settings.from_env({
        "APP_ENV": "production", "PG_HOST": "ep-example.aws.neon.tech", "PG_SECRET_NAME": "rag/neon",
    }), secrets)
    assert store.user == "neon_owner"
    assert store.password == "secret-password"
    assert store.sslmode == "require"


def test_pgvector_does_not_read_a_hardcoded_secret():
    secrets = MagicMock()
    secrets.get_json.side_effect = AssertionError("No secret configured")
    store = PgVectorStore.from_settings(Settings.from_env({"PG_PASSWORD": "explicit"}), secrets)
    assert store.password == "explicit"
    secrets.get_json.assert_not_called()


def test_pgvector_secret_failure_is_not_silently_replaced_by_default_password():
    secrets = MagicMock()
    secrets.get_json.side_effect = RuntimeError("password=do-not-expose")
    with pytest.raises(ConfigError) as exc:
        PgVectorStore.from_settings(Settings.from_env({"PG_SECRET_NAME": "rag/database"}), secrets)
    assert "do-not-expose" not in str(exc.value)


def test_pgvector_from_database_url_env():
    store = PgVectorStore.from_settings(Settings.from_env({
        "APP_ENV": "production",
        "DATABASE_URL": "postgresql://neondb_owner:s3cret@ep-example.us-east-2.aws.neon.tech/neondb?sslmode=require",
    }))
    assert store.host == "ep-example.us-east-2.aws.neon.tech"
    assert store.dbname == "neondb"
    assert store.user == "neondb_owner"
    assert store.password == "s3cret"
    assert store.sslmode == "require"


def test_pgvector_from_secret_database_url():
    secrets = MagicMock()
    secrets.get_json.return_value = {
        "database_url": "postgresql://neondb_owner:s3cret@ep-example.aws.neon.tech/neondb?sslmode=require",
    }
    store = PgVectorStore.from_settings(Settings.from_env({
        "APP_ENV": "production", "PG_SECRET_NAME": "rag/neon",
    }), secrets)
    assert store.host == "ep-example.aws.neon.tech"
    assert store.dbname == "neondb"
    assert store.user == "neondb_owner"


def test_pgvector_invalid_database_url_is_rejected_without_leaking_it():
    with pytest.raises(ConfigError) as exc:
        PgVectorStore.from_settings(Settings.from_env({"DATABASE_URL": "postgresql://u:p@h/db?bad=="}))
    assert "p@h" not in str(exc.value)


def test_pgvector_production_requires_credentials():
    with pytest.raises(ConfigError):
        PgVectorStore.from_settings(Settings.from_env({"APP_ENV": "production", "PG_HOST": "db.example.com"}))
