"""Run against an isolated database with RAG_TEST_PG_DSN; never uses production settings."""
import os
import uuid

import pytest
import psycopg

from rag.core.errors import ConfigError
from rag.core.models import VectorRecord
from rag.providers.postgres_vector import PgVectorStore


@pytest.fixture
def pg_store():
    dsn = os.environ.get("RAG_TEST_PG_DSN")
    if not dsn:
        pytest.skip("Set RAG_TEST_PG_DSN to run real pgvector integration tests")
    table = "test_vectors_" + uuid.uuid4().hex[:16]
    with psycopg.connect(dsn, autocommit=True) as conn:
        conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
        store = PgVectorStore(table=table, conn=conn)
        try:
            yield store, conn
        finally:
            conn.execute(f"DROP TABLE IF EXISTS {table}")


def test_legacy_table_migration_preserves_vectors_in_each_index(pg_store):
    store, conn = pg_store
    conn.execute(f"CREATE TABLE {store.table} (id text PRIMARY KEY, index_name text NOT NULL, embedding vector(3), metadata jsonb NOT NULL DEFAULT '{{}}')")
    conn.execute(f"INSERT INTO {store.table} VALUES ('same-chunk', 'old-model', '[1,0,0]', '{{\"text\":\"old text\"}}')")
    store.bind("new-model")
    store.ensure_index(3)
    store.upsert([VectorRecord("same-chunk", [0, 1, 0], {"text": "new text"})])
    store.bind("old-model")
    assert store.query([1, 0, 0], 5)[0].text == "old text"
    store.bind("new-model")
    assert store.query([0, 1, 0], 5)[0].text == "new text"
    store.delete(["same-chunk"])
    store.bind("old-model")
    assert store.query([1, 0, 0], 5)[0].text == "old text"
    store.ensure_index(3)  # Migration remains idempotent.


def test_new_table_keeps_identical_chunk_ids_in_two_indices(pg_store):
    store, conn = pg_store
    store.bind("blue")
    store.ensure_index(3)
    store.upsert([VectorRecord("chunk", [1, 0, 0], {"text": "blue"})])
    store.bind("green")
    store.ensure_index(3)
    store.upsert([VectorRecord("chunk", [0, 1, 0], {"text": "green"})])
    assert conn.execute(f"SELECT count(*) FROM {store.table}").fetchone()[0] == 2
    store.bind("blue")
    assert store.query([1, 0, 0], 1)[0].text == "blue"


def test_dimension_mismatch_leaves_existing_data_untouched(pg_store):
    store, conn = pg_store
    store.bind("blue")
    store.ensure_index(3)
    store.upsert([VectorRecord("chunk", [1, 0, 0], {"text": "preserved"})])
    with pytest.raises(ConfigError):
        store.ensure_index(4)
    assert store.query([1, 0, 0], 1)[0].text == "preserved"
