-- Dev/first-init bootstrap, run once by the postgres image (docker-entrypoint-initdb.d)
-- as the bootstrap superuser against $POSTGRES_DB. Safe to re-run manually with psql.
--
-- Roles (database.md, plan B15):
--   qumind_owner  owns the schema; used ONLY for migrations, purge, admin CLI writes.
--   qumind_app    runtime role: LOGIN, NOSUPERUSER, NOBYPASSRLS, non-owner => RLS applies.
--   qumind_sweeper NOLOGIN owner of the B16 SECURITY DEFINER sweeper functions (spec D31).
--                 Not the table owner, not BYPASSRLS; granted to qumind_owner WITHOUT inherit.
--
-- Passwords come from the container env (QUMIND_DB_OWNER_PASSWORD / QUMIND_DB_APP_PASSWORD),
-- set in docker-compose.yaml with dev-only defaults. Never commit real secrets.

\set ON_ERROR_STOP on
\getenv owner_pw QUMIND_DB_OWNER_PASSWORD
\getenv app_pw QUMIND_DB_APP_PASSWORD

SELECT format('CREATE ROLE qumind_owner LOGIN NOSUPERUSER NOBYPASSRLS NOCREATEDB NOCREATEROLE PASSWORD %L', :'owner_pw')
WHERE NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'qumind_owner') \gexec
SELECT format('CREATE ROLE qumind_app LOGIN NOSUPERUSER NOBYPASSRLS NOCREATEDB NOCREATEROLE PASSWORD %L', :'app_pw')
WHERE NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'qumind_app') \gexec
-- D31: NOLOGIN sweeper role; no password.
SELECT 'CREATE ROLE qumind_sweeper NOLOGIN NOSUPERUSER NOBYPASSRLS NOINHERIT'
WHERE NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'qumind_sweeper') \gexec

-- Re-assert attributes and passwords on re-run.
SELECT format('ALTER ROLE qumind_owner LOGIN NOSUPERUSER NOBYPASSRLS PASSWORD %L', :'owner_pw') \gexec
SELECT format('ALTER ROLE qumind_app LOGIN NOSUPERUSER NOBYPASSRLS PASSWORD %L', :'app_pw') \gexec
ALTER ROLE qumind_sweeper NOLOGIN NOSUPERUSER NOBYPASSRLS NOINHERIT;

-- D31 (PG16+ syntax): owner can SET ROLE to the sweeper (to create functions owned by it)
-- but does not inherit its privileges. Idempotent: re-granting updates the options in place.
GRANT qumind_sweeper TO qumind_owner WITH INHERIT FALSE, SET TRUE;

-- pgvector (>= 0.8, plan B19). Creating an extension needs superuser, hence done here.
CREATE EXTENSION IF NOT EXISTS vector;

-- Database and schema access.
-- PUBLIC gets CONNECT and TEMP on new databases by default; revoke on the current (qumind) DB
-- and grant CONNECT explicitly. qumind_app deliberately gets NO TEMP (no temp tables needed at
-- runtime); qumind_owner gets TEMP for migrations/admin tooling.
SELECT format('REVOKE ALL ON DATABASE %I FROM PUBLIC', current_database()) \gexec
SELECT format('ALTER DATABASE %I OWNER TO qumind_owner', current_database()) \gexec
SELECT format('GRANT CONNECT ON DATABASE %I TO qumind_owner, qumind_app', current_database()) \gexec
SELECT format('GRANT TEMPORARY ON DATABASE %I TO qumind_owner', current_database()) \gexec

ALTER SCHEMA public OWNER TO qumind_owner;
REVOKE CREATE ON SCHEMA public FROM PUBLIC;
GRANT USAGE ON SCHEMA public TO qumind_app;
GRANT USAGE, CREATE ON SCHEMA public TO qumind_sweeper;

-- Default privileges for objects later created by qumind_owner (migrations).
-- Deliberately conservative: NO blanket table DML. Per B15 the app role gets SELECT only on
-- client_app/api_key and RLS-scoped DML elsewhere, so each migration grants table privileges
-- explicitly. Only sequences and function EXECUTE defaults are set here.
ALTER DEFAULT PRIVILEGES FOR ROLE qumind_owner IN SCHEMA public
    GRANT USAGE, SELECT ON SEQUENCES TO qumind_app;
-- Functions (incl. SECURITY DEFINER sweepers, B16) default to EXECUTE for PUBLIC; revoke so
-- migrations must grant EXECUTE to qumind_app deliberately. Must be global (no IN SCHEMA):
-- a schema-scoped revoke cannot remove the built-in global PUBLIC EXECUTE default.
ALTER DEFAULT PRIVILEGES FOR ROLE qumind_owner
    REVOKE EXECUTE ON FUNCTIONS FROM PUBLIC;
