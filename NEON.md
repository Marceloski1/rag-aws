# Migración RDS → Neon

Neon es PostgreSQL compatible con `pgvector`; el provider `PgVectorStore`
(`src/rag/providers/postgres_vector.py`) no cambia de SQL. Solo cambian
endpoint, credenciales y una comprobación de CI que consultaba RDS.

## Red

Neon es un endpoint público (`*.aws.neon.tech`, TLS obligatorio). Lambda debe
tener salida a internet: subred pública con IGW o la privada con NAT de
`infrastructure/dev-foundation.yaml`. Sin salida (privada sin NAT) la conexión
fallará por timeout aunque host y credenciales sean correctos. Ya no hace falta
ningún grupo de seguridad ni endpoint VPC para la base de datos; S3 y Secrets
Manager siguen accesibles por sus endpoints públicos.

## Pasos

1. Crear proyecto y base en Neon (por defecto `neondb`). En el editor SQL o al
   primer arranque se crea la extensión al ejecutar `ensure_index`:
   `CREATE EXTENSION IF NOT EXISTS vector` (el rol `neondb_owner` puede).
2. Copiar la connection string **directa** (no la de pooler `-pooler`): el
   pooler de Neon opera en modo transacción y este código usa
   `pg_advisory_xact_lock` y transacciones; Lambda además tiene baja
   concurrencia, así que la conexión directa con `connect_timeout=15` absorbe
   el arranque en frío de la compute (scale-to-zero).
3. Guardar en Secrets Manager como `rag/neon`:
   `{"database_url": "postgresql://neondb_owner:***@ep-xxx.aws.neon.tech/neondb?sslmode=require"}`
   (alternativa: `{"username": "...", "password": "..."}` + `PG_HOST`).
4. GitHub: secretos `PG_HOST=ep-xxx.aws.neon.tech`, `PG_DATABASE=neondb`,
   `PG_USER=neondb_owner`; variable/secreto `PG_SECRET_NAME=rag/neon`.
   El preflight rechaza hosts que no terminen en `.neon.tech`, para que un
   endpoint RDS residual no se despliegue por error.
5. Desplegar (push a `main` o workflow). Parámetros SAM: `PgHost`,
   `PgDatabase=neondb`, `PgUser`, `PgSecretName=rag/neon`.
6. Verificar la función `diagnose`: debe devolver `AUTH_OK`. Después,
   reindexar desde S3 (`rag/handlers/reindex.py`): los vectores se regeneran
   desde los documentos, no hace falta migrar datos con `pg_dump`.
   Alternativamente, migrar la tabla con `pg_dump`/`pg_restore` si se quieren
   conservar embeddings exactos.
7. Solo tras verificar 5–6: borrar la instancia RDS y su secreto
   (`rds!db-...`), que ya no guardan nada necesario. Rollback = volver a poner los
   valores RDS anteriores en GitHub/SAM y redesplegar antes de borrarlos.

## Notas

- `DATABASE_URL` también se acepta como variable de entorno (local/pruebas);
  en Lambda la credencial vive en el secreto, nunca en texto plano del stack.
- El parámetro `PgUser` sigue siendo opcional: si va vacío se usa el usuario
  de la `database_url` o del secreto.
