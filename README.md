# SpecialTopics — CVE Triage Assistant

A machine learning system that prioritizes Common Vulnerabilities and Exposures (CVEs) for security analyst review.

## Team

- Abdallah Salaimeh
- Dana Kharouf

## Project Scope

The system estimates the probability that a CVE belongs to the CRITICAL severity class and ranks CVEs to support security triage. The prediction is a prioritization estimate, not a replacement for a CVSS score or analyst review.

## Requirements

- Python 3.13
- Docker Desktop (for the Phase 1 Docker image and Phase 2 services)

## Installation

Create and activate a virtual environment from the project root.

### Windows PowerShell

```powershell
py -3.13 -m venv virenv
.\virenv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

### macOS / Linux

```bash
python3.13 -m venv virenv
source virenv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

## Run Tests

```bash
pytest -q
```

## Phase 1: Run the Training Pipeline Locally

```bash
python -m specialtopics.pipeline
```

## Phase 1: Run Batch Ranking

The exported model must be available in the local `models/` directory.

### Windows PowerShell

```powershell
python -m specialtopics.cli `
  --input data/day_sample.csv `
  --output data/ranked.csv
```

### macOS / Linux

```bash
python -m specialtopics.cli \
  --input data/day_sample.csv \
  --output data/ranked.csv
```

The output CSV contains exactly these columns:

- `cve_id`
- `rank`
- `score`
- `model_version`

Rank 1 is the highest-priority CVE for review.

## Phase 1: Build and Run the Docker Image

Build the image (same command on Windows, macOS, and Linux):

```bash
docker build -t cve-triage:0.1.0 .
```

Run it against the local sample file.

### Windows PowerShell

```powershell
docker run --rm `
  -v "${PWD}/data:/data" `
  cve-triage:0.1.0 `
  --input /data/day_sample.csv `
  --output /data/ranked.csv
```

### macOS / Linux

```bash
docker run --rm \
  -v "$(pwd)/data:/data" \
  cve-triage:0.1.0 \
  --input /data/day_sample.csv \
  --output /data/ranked.csv
```

## Phase 1: Publish and Run the Docker Hub Image

The published Phase 1 image is `salaimeha/cve-triage:0.1.0`.

### Windows PowerShell

```powershell
$DockerHubUser = "salaimeha"
$Image = "$DockerHubUser/cve-triage:0.1.0"

docker login --username $DockerHubUser
docker build -t $Image .
docker push $Image
```

To run the published image, put the course-provided `day_sample.csv` in the local `data/` directory:

```powershell
docker run --rm `
  -v "${PWD}/data:/data" `
  $Image `
  --input /data/day_sample.csv `
  --output /data/ranked.csv
```

### macOS / Linux

```bash
docker login --username salaimeha
docker build -t salaimeha/cve-triage:0.1.0 .
docker push salaimeha/cve-triage:0.1.0
```

To run the published image, put the course-provided `day_sample.csv` in the local `data/` directory:

```bash
docker run --rm \
  -v "$(pwd)/data:/data" \
  salaimeha/cve-triage:0.1.0 \
  --input /data/day_sample.csv \
  --output /data/ranked.csv
```

Check the output with the course-provided checker (use the checker path supplied with your course data):

### Windows PowerShell

```powershell
python .\check_submission.py .\data\ranked.csv
```

### macOS / Linux

```bash
python check_submission.py data/ranked.csv
```

## Phase 2: Configure and Start the Services

Copy `.env.example` to `.env`, fill in the local database values, and keep `.env` private. Do not commit `.env`.

### Windows PowerShell

```powershell
Copy-Item .env.example .env
notepad .env
```

### macOS / Linux

```bash
cp .env.example .env
open -e .env
```

Build the services and start PostgreSQL and MLflow (same commands on Windows, macOS, and Linux):

```bash
docker compose build
docker compose up -d db mlflow
docker compose ps
```

Wait until the database and MLflow services report as healthy.

The MLflow UI is available at `http://127.0.0.1:5001`, and the API is available at `http://127.0.0.1:8000`.

## Phase 2: Train and Register the Production Model

Run the training pipeline against the MLflow server managed by Docker Compose:

```bash
docker compose run --rm --no-deps api python -m specialtopics.phase2_training
```

Wait for confirmation that a new `cve-triage` model version received the `production` alias. Then start or recreate the API container:

```bash
docker compose up -d --force-recreate api
```

Check the API health endpoint.

### Windows PowerShell

```powershell
Invoke-RestMethod http://127.0.0.1:8000/health
```

### macOS / Linux

```bash
curl --fail http://127.0.0.1:8000/health
```

If the health endpoint reports fallback mode, resolve the production-model loading issue before replaying the days.

## Phase 2: Replay the Supplied Days

With the API running and healthy, replay the CSV files in `replay_days/` in date order (same command on Windows, macOS, and Linux):

```bash
python -m specialtopics.replay
```

The replay script sends the CVE ID, publication time, CWE ranking field, and configured model feature columns to `POST /rank`. It does not send severity labels. The script stops and reports the day if the API returns a non-success response.

The replay data stays local. Do not commit `replay_days/` or the course datasets.

## Phase 2: Evaluate the Served Results

Run the evaluator inside the API container so it can connect to PostgreSQL (same command on Windows, macOS, and Linux):

```bash
docker compose run --rm --no-deps api python -m specialtopics.evaluate_served
```

The evaluator writes:

- `reports/served_report.md`
- `docs/report.md`

It also appends measured Phase 2 served-model results to `docs/model_card.md`. The report compares Critical and High/Critical capture@K for the served model and the V0 baseline, per day and overall, and lists fallback days.

Check that the reports exist and inspect the generated results.

### Windows PowerShell

```powershell
Get-Item .\reports\served_report.md
Get-Item .\docs\report.md
Get-Content .\reports\served_report.md
python -c "from pathlib import Path; print(len(Path('docs/report.md').read_text(encoding='utf-8').split()))"
```

### macOS / Linux

```bash
ls -l reports/served_report.md docs/report.md
cat reports/served_report.md
python -c "from pathlib import Path; print(len(Path('docs/report.md').read_text(encoding='utf-8').split()))"
```

If `docs/report.md` is greater than 1,500 words, shorten it before submitting.

## Phase 2: Evidence Screenshots

Save the required real-run screenshots in `docs/phase2-evidence/` using these exact filenames:

1. `compose-services.png` — `docker compose ps` showing PostgreSQL, MLflow, and API running and healthy.
2. `production-alias.png` — MLflow UI showing registered model `cve-triage` and the `production` alias.
3. `rank-response.png` — successful `POST /rank` response showing the day, model version, fallback value, and ranking.
4. `fallback-response.png` — API response while the production model is unavailable, showing fallback mode and version `v0`.
5. `postgres-results.png` — PostgreSQL query output showing ranking rows grouped by day.

Create the screenshot directory.

### Windows PowerShell

```powershell
New-Item -ItemType Directory -Force .\docs\phase2-evidence | Out-Null
```

### macOS / Linux

```bash
mkdir -p docs/phase2-evidence
```

To capture fallback evidence, stop MLflow and restart the API.

### Windows PowerShell

```powershell
docker compose stop mlflow
docker compose restart api
Start-Sleep -Seconds 5
Invoke-RestMethod http://127.0.0.1:8000/health
```

After capturing the fallback response, restore MLflow and recreate the API:

```powershell
docker compose start mlflow
Start-Sleep -Seconds 10
docker compose up -d --force-recreate api
```

### macOS / Linux

```bash
docker compose stop mlflow
docker compose restart api
sleep 5
curl --fail http://127.0.0.1:8000/health
```

After capturing the fallback response, restore MLflow and recreate the API:

```bash
docker compose start mlflow
sleep 10
docker compose up -d --force-recreate api
```

Capture the PostgreSQL results (same command on Windows, macOS, and Linux):

```bash
docker compose exec -T db psql -U triage_app -d cve_triage -c "SELECT day, COUNT(*) FROM ranked_cves GROUP BY day ORDER BY day;"
```

Add the five screenshots to `docs/phase2-evidence/`. The evidence guide is `docs/phase2-evidence.md`.

## Phase 2: Stop the Services

```bash
docker compose down
```

The named PostgreSQL and MLflow volumes retain their data. To remove those volumes and their stored database and MLflow data, run:

```bash
docker compose down -v
```

## Model

The system uses a four-class Logistic Regression classifier with TF-IDF text features and categorical features. The final model is registered in MLflow as `cve-triage`. The Phase 2 API loads the configured `production` alias. The Phase 1 batch-ranking CLI uses the exported model artifact packaged inside the Docker image.
