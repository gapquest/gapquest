-- MLflow tracking for the nightly job (see docs/mlops.md).
--
-- * Schema `mlflow`: MLflow creates and upgrades its own tables here on first use
--   (the job connects with search_path=mlflow). It is not in the API's exposed
--   schemas, and the app's roles get no access.
-- * Bucket `mlflow`: model files and run reports, written through Storage's S3
--   API with an S3 access key. Private: no policies for app users.

create schema if not exists mlflow;
revoke all on schema mlflow from public, anon, authenticated;

-- Storage's tables exist only where the Storage service runs (not in a bare
-- database, as in CI).
do $$
begin
  if to_regclass('storage.buckets') is not null then
    insert into storage.buckets (id, name, public)
    values ('mlflow', 'mlflow', false)
    on conflict (id) do nothing;
  end if;
end
$$;
