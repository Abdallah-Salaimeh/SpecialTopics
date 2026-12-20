# Phase 2 Evidence

Save the screenshots listed below in `docs/phase2-evidence/` using the exact filenames shown. Screenshots should show the real local run.

1. `compose-services.png` — `docker compose ps` showing PostgreSQL, MLflow, and API running and healthy.
2. `production-alias.png` — MLflow UI showing registered model `cve-triage` and the `production` alias.
3. `rank-response.png` — successful `POST /rank` response showing day, model version, fallback value, and ranking.
4. `fallback-response.png` — API response after the production model is unavailable, showing fallback mode and version `v0`.
5. `postgres-results.png` — query output showing ranking rows grouped by day.

## Compose services

![Compose services](phase2-evidence/compose-services.png)

## Production model alias

![Production alias](phase2-evidence/production-alias.png)

## Successful API ranking

![Rank response](phase2-evidence/rank-response.png)

## Fallback response

![Fallback response](phase2-evidence/fallback-response.png)

## PostgreSQL results

![PostgreSQL rows](phase2-evidence/postgres-results.png)

## Reproducible commands

```bash
docker compose ps
python -m specialtopics.replay
docker compose run --rm --no-deps api python -m specialtopics.evaluate_served
```

Create the screenshot folder:

```bash
mkdir -p docs/phase2-evidence
```
