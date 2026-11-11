from __future__ import annotations

import json
import re
from typing import Any, Sequence

from rag.core.errors import ConfigError
from rag.core.interfaces import VectorStore
from rag.core.models import SearchHit, VectorRecord
from rag.core.settings import Settings


class PgVectorStore(VectorStore):
    name = "pgvector"

    def __init__(
        self,
        host: str = "localhost",
        port: int = 5432,
        dbname: str = "rag",
        user: str = "postgres",
        password: str = "postgres",
        sslmode: str = "disable",
        table: str = "rag_vectors",
        conn: Any = None,
    ) -> None:
        super().__init__()
        if not re.match(r"^[a-zA-Z_][a-zA-Z0-9_]*$", table):
            raise ConfigError(f"Nombre de tabla inválido: {table}")
        self.host = host
        self.port = port
        self.dbname = dbname
        self.user = user
        self.password = password
        self.sslmode = sslmode
        self.table = table
        self._conn = conn

    @classmethod
    def from_settings(cls, settings: Settings, secrets=None) -> "PgVectorStore":
        return cls(
            host=settings.get("PG_HOST", "localhost") or "localhost",
            port=int(settings.get("PG_PORT", "5432") or "5432"),
            dbname=settings.get("PG_DATABASE", "rag") or "rag",
            user=settings.get("PG_USER", "postgres") or "postgres",
            password=settings.get("PG_PASSWORD", "postgres") or "postgres",
            sslmode=settings.get("PG_SSLMODE", "disable") or "disable",
            table=settings.get("PG_TABLE", "rag_vectors") or "rag_vectors",
        )

    def _connect(self):
        if self._conn is not None and self._conn.closed is not True:
            return self._conn
        import psycopg

        self._conn = psycopg.connect(
            host=self.host,
            port=self.port,
            dbname=self.dbname,
            user=self.user,
            password=self.password,
            sslmode=self.sslmode,
            autocommit=True,
        )
        return self._conn

    def ensure_index(self, dimensions: int, metric: str = "cosine") -> None:
        conn = self._connect()
        with conn.cursor() as cur:
            cur.execute("CREATE EXTENSION IF NOT EXISTS vector;")

            # Si la tabla ya existe, verificar que las dimensiones coincidan
            cur.execute(
                """
                SELECT atttypmod
                FROM pg_attribute
                WHERE attrelid = to_regclass(%s) AND attname = 'embedding';
                """,
                (self.table,),
            )
            row = cur.fetchone()
            if row and row[0] is not None and row[0] > 0 and row[0] != dimensions:
                raise ConfigError(
                    f"El índice '{self.table}' tiene {row[0]} dimensiones y el provider usa {dimensions}"
                )

            cur.execute(
                f"""
                CREATE TABLE IF NOT EXISTS {self.table} (
                    id TEXT PRIMARY KEY,
                    index_name TEXT NOT NULL,
                    embedding vector({dimensions}),
                    metadata JSONB NOT NULL DEFAULT '{{}}'::jsonb
                );
                """
            )
            cur.execute(
                f"CREATE INDEX IF NOT EXISTS idx_{self.table}_index_name ON {self.table} (index_name);"
            )

            op_class = "vector_cosine_ops"
            if metric in ("l2", "euclidean"):
                op_class = "vector_l2_ops"
            elif metric in ("ip", "inner_product", "dotproduct"):
                op_class = "vector_ip_ops"

            cur.execute(
                f"CREATE INDEX IF NOT EXISTS idx_{self.table}_hnsw_cosine ON {self.table} USING hnsw (embedding {op_class});"
            )

    def upsert(self, records: Sequence[VectorRecord]) -> None:
        if not records:
            return
        conn = self._connect()
        sql = f"""
        INSERT INTO {self.table} (id, index_name, embedding, metadata)
        VALUES (%s, %s, %s::vector, %s::jsonb)
        ON CONFLICT (id) DO UPDATE SET
            embedding = EXCLUDED.embedding,
            metadata = EXCLUDED.metadata,
            index_name = EXCLUDED.index_name
        """
        params = [
            (
                r.id,
                self.index_name,
                json.dumps(r.values),
                json.dumps(r.metadata),
            )
            for r in records
        ]
        with conn.cursor() as cur:
            cur.executemany(sql, params)

    def query(
        self,
        vector: Sequence[float],
        top_k: int,
        filter: dict[str, Any] | None = None,
    ) -> list[SearchHit]:
        conn = self._connect()
        vec_str = json.dumps(list(vector))
        where_clauses = ["index_name = %s"]
        params: list[Any] = [vec_str, self.index_name]

        if filter:
            where_clauses.append("metadata @> %s::jsonb")
            params.append(json.dumps(filter))

        params.extend([vec_str, top_k])
        where_sql = " AND ".join(where_clauses)
        sql = f"""
        SELECT id, 1 - (embedding <=> %s::vector) AS score, metadata
        FROM {self.table}
        WHERE {where_sql}
        ORDER BY embedding <=> %s::vector
        LIMIT %s
        """
        with conn.cursor() as cur:
            cur.execute(sql, params)
            rows = cur.fetchall()
            return [
                SearchHit(
                    id=str(row[0]),
                    score=float(row[1]),
                    metadata=row[2] if isinstance(row[2], dict) else json.loads(row[2] or "{}"),
                )
                for row in rows
            ]

    def delete(self, ids: Sequence[str]) -> None:
        if not ids:
            return
        conn = self._connect()
        sql = f"DELETE FROM {self.table} WHERE index_name = %s AND id = ANY(%s)"
        with conn.cursor() as cur:
            cur.execute(sql, (self.index_name, list(ids)))
