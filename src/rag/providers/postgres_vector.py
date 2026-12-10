from __future__ import annotations

import json
import re
from threading import RLock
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
        self._lock = RLock()

    @classmethod
    def from_settings(cls, settings: Settings, secrets=None) -> "PgVectorStore":
        production = settings.app_env.lower() != "development"
        password = settings.get("PG_PASSWORD")
        user = settings.get("PG_USER")
        host = settings.get("PG_HOST")
        dbname = settings.get("PG_DATABASE")
        port = settings.get("PG_PORT")
        sslmode = settings.get("PG_SSLMODE")
        database_url = settings.get("DATABASE_URL")
        secret_name = settings.get("PG_SECRET_NAME")
        if secret_name:
            if secrets is None:
                raise ConfigError("PG_SECRET_NAME requiere un proveedor de secretos")
            try:
                creds = secrets.get_json(secret_name)
            except Exception:
                raise ConfigError("No se pudo leer el secreto de PostgreSQL") from None
            database_url = (
                creds.get("database_url") or creds.get("DATABASE_URL") or creds.get("url")
                or creds.get("connection_string") or database_url
            )
            password = creds.get("password") or creds.get("PG_PASSWORD") or creds.get("pg_password") or password
            user = user or creds.get("username") or creds.get("pg_user") or creds.get("user")
            host = host or creds.get("host")
            dbname = dbname or creds.get("dbname") or creds.get("database")
            port = port or creds.get("port")
            if not database_url and (not isinstance(password, str) or not password):
                raise ConfigError("El secreto de PostgreSQL no contiene password ni database_url")
        if database_url:
            try:
                from psycopg.conninfo import conninfo_to_dict

                parsed = conninfo_to_dict(database_url)
            except Exception:
                raise ConfigError("DATABASE_URL de PostgreSQL no es válida") from None
            host = parsed.get("host") or host
            dbname = parsed.get("dbname") or dbname
            port = parsed.get("port") or port
            user = parsed.get("user") or user
            password = parsed.get("password") or password
            sslmode = parsed.get("sslmode") or sslmode
        if production and (not password or not user):
            raise ConfigError("Configura las credenciales de PostgreSQL mediante PG_SECRET_NAME o PG_USER/PG_PASSWORD")

        return cls(
            host=host if host else (settings.require("PG_HOST") if production else "localhost"),
            port=int(port or "5432"),
            dbname=dbname or "neondb",
            user=user or "postgres",
            password=password or "postgres",
            sslmode=sslmode or ("require" if production or database_url else "disable"),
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
            connect_timeout=15,
        )
        return self._conn

    def ensure_index(self, dimensions: int, metric: str = "cosine") -> None:
        conn = self._connect()
        with self._lock, conn.transaction(), conn.cursor() as cur:
            cur.execute("SELECT pg_advisory_xact_lock(hashtext(%s))", (f"rag-schema:{self.table}",))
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
                    id TEXT NOT NULL,
                    index_name TEXT NOT NULL,
                    embedding vector({dimensions}),
                    metadata JSONB NOT NULL DEFAULT '{{}}'::jsonb,
                    PRIMARY KEY (index_name, id)
                );
                """
            )
            # Upgrade the original id-only key atomically, preserving all rows.
            # Table names are restricted to a single SQL identifier in __init__.
            cur.execute(f"""
                DO $migration$
                DECLARE pk_name text; pk_columns text[];
                BEGIN
                    SELECT c.conname,
                           ARRAY(SELECT a.attname::text
                                 FROM unnest(c.conkey) WITH ORDINALITY k(attnum, position)
                                 JOIN pg_attribute a ON a.attrelid = c.conrelid AND a.attnum = k.attnum
                                 ORDER BY k.position)
                    INTO pk_name, pk_columns
                    FROM pg_constraint c
                    WHERE c.conrelid = '{self.table}'::regclass AND c.contype = 'p';
                    IF pk_columns = ARRAY['id'] THEN
                        EXECUTE format('ALTER TABLE %I DROP CONSTRAINT %I', '{self.table}', pk_name);
                        ALTER TABLE {self.table} ADD PRIMARY KEY (index_name, id);
                    ELSIF pk_name IS NULL THEN
                        ALTER TABLE {self.table} ADD PRIMARY KEY (index_name, id);
                    ELSIF pk_columns <> ARRAY['index_name', 'id'] THEN
                        RAISE EXCEPTION 'Unexpected vector table primary key';
                    END IF;
                END $migration$;
            """)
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
        ON CONFLICT (index_name, id) DO UPDATE SET
            embedding = EXCLUDED.embedding,
            metadata = EXCLUDED.metadata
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
        with self._lock, conn.cursor() as cur:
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
        with self._lock, conn.cursor() as cur:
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
        with self._lock, conn.cursor() as cur:
            cur.execute(sql, (self.index_name, list(ids)))

    def check_health(self) -> None:
        with self._lock, self._connect().cursor() as cur:
            cur.execute("SELECT 1")

    def close(self) -> None:
        with self._lock:
            if self._conn is not None:
                self._conn.close()
                self._conn = None

    def list_documents(self) -> list[dict]:
        with self._lock, self._connect().cursor() as cur:
            cur.execute(
                f"SELECT metadata->>'source', count(*) FROM {self.table} "
                "WHERE index_name = %s GROUP BY metadata->>'source' ORDER BY 1",
                (self.index_name,),
            )
            return [{"archivo": row[0] or "desconocido", "chunks": row[1]} for row in cur.fetchall()]
