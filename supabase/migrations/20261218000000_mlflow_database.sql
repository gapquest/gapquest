-- MLflow moves from the `mlflow` schema to a separate `mlflow` database on the same
-- server (see docs/mlops.md). Supabase's connection pooler ignores the
-- search_path startup option, so MLflow could not be kept to its schema. The
-- schema was never used (MLflow's first run stopped before creating anything).
--
-- The database itself is created once by hand, in the SQL editor:
--   create database mlflow;
-- (CREATE DATABASE cannot run inside a migration's transaction.)
-- The `mlflow` storage bucket stays.

drop schema if exists mlflow;
