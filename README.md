# GCP MLOps Pipeline

This repository contains an end-to-end Machine Learning pipeline deployed on Google Cloud Platform, utilizing BigQuery, Vertex AI Custom Training, Vertex AI Endpoint, Model Monitoring, and Kubeflow Pipelines, all orchestrated via GitHub Actions CI/CD.

## Architecture

```mermaid
flowchart LR
    subgraph CI[CI/CD · GitHub Actions]
        P[git push] --> T[Tests + offline compile]
        T --> A[Auth via Workload Identity Federation]
        A --> B[Build + push training image to Artifact Registry]
        B --> C[Compile Kubeflow pipeline]
        C --> D[Submit PipelineJob to Vertex AI]
    end
    ING[ingest_to_bq.py<br/>run once] -.-> BQ
    subgraph VP[Vertex AI Pipeline run · Kubeflow Pipelines]
        BQ[(BigQuery<br/>breast_cancer)] --> TR[Custom training job<br/>RandomForest]
        TR --> M[(Cloud Storage<br/>model.joblib)]
        M --> R[Model Registry<br/>ModelUploadOp]
        R -->|deploy_model = true| E[Endpoint create + deploy]
    end
    D --> VP
    TR -.-> X[Vertex AI Experiments<br/>accuracy and F1]
    E -.-> MON[Model Monitoring<br/>separate script · skew and drift]
```

- **Data Layer:** `src/data/ingest_to_bq.py` loads the Sklearn Breast Cancer dataset into BigQuery.
- **Training Pipeline (`src/training/train.py`):**
  - Reads from BigQuery.
  - Trains a Scikit-Learn `RandomForestClassifier`.
  - Tracks metrics and parameters via Vertex AI Experiments.
  - Uploads the serialized model (`model.joblib`) to Google Cloud Storage.
  - `--local` runs an offline smoke test on sklearn's built-in dataset (no GCP, no network).
- **Orchestration (`src/pipeline/pipeline.py`):**
  - Kubeflow Pipeline (KFP) orchestrating:
    1. Custom Training Job (executing the container).
    2. Model upload to Vertex AI Model Registry.
    3. Endpoint creation (only when `deploy_model` is true).
    4. Model deployment to Endpoint (only when `deploy_model` is true).
- **Monitoring (`src/deployment/monitoring.py`):**
  - A **separate script**, run manually after an endpoint exists, that configures Vertex AI Model Monitoring to track feature skew and prediction drift against BigQuery baseline. It generates an analysis instance schema YAML (plain list instances from the pre-built sklearn serving container) and uploads it to GCS.
  - **The first analysis runs after one monitoring interval** (24 hours by default, `--monitor_interval_hours 1` for demos) **and needs prediction traffic**; no traffic means no analysis.
- **CI/CD (`.github/workflows/mlops-pipeline.yml`):**
  - Using Workload Identity Federation for secure GCP auth.
  - `test` job needs no secrets: ruff, pytest, and offline pipeline compile.
  - `build-and-deploy` job runs only when the repository variable `ENABLE_GCP_DEPLOY` equals `'true'`.
  - Builds and pushes custom training Docker image to Artifact Registry.
  - Compiles the pipeline.json and submits a PipelineJob to Vertex AI with `deploy_model` from the `workflow_dispatch` input (`false` for push events).

## Setup Instructions

### Prerequisites
1. A Google Cloud Project with Billing enabled.
2. Enable APIs: `bigquery.googleapis.com`, `aiplatform.googleapis.com`, `artifactregistry.googleapis.com`, `storage.googleapis.com`.
3. Create a Google Cloud Storage Bucket for pipeline root and model artifacts.
4. Create an Artifact Registry repository (Docker format) named `mlops-docker-repo` in `us-central1`.
5. See [docs/SETUP.md](docs/SETUP.md) for copy-pasteable `gcloud` commands, Workload Identity Federation setup, and the exact GitHub secrets/variable to configure.

### Quick local check
No GCP credentials or network needed (beyond installing dependencies):

```bash
pip install -r requirements.txt -r requirements-dev.txt
python src/training/train.py --local
ruff check .
pytest -v
python src/pipeline/pipeline.py --project_id test-project --bucket_name test-bucket --output /tmp/pipeline.json
```

### Run it on GCP
1. Complete the cloud and GitHub setup in [docs/SETUP.md](docs/SETUP.md).
2. Ingest the dataset once into BigQuery: `python src/data/ingest_to_bq.py --project_id YOUR_PROJECT_ID`.
3. Push to `main` (or use `workflow_dispatch` with `deploy=false`) to run tests, train and register the model without creating a billable endpoint.
4. To deploy an endpoint, set `ENABLE_GCP_DEPLOY=true` and trigger `workflow_dispatch` with `deploy=true`.
5. Optionally create a monitoring job with `src/deployment/monitoring.py` (separate script; first analysis after one interval, needs prediction traffic).
6. Run `src/deployment/cleanup.py` after demos to remove billable resources.

### Local Execution (If required)
To run the BigQuery ingestion manually:
```bash
python src/data/ingest_to_bq.py --project_id YOUR_PROJECT_ID
```
Ensure you have `gcloud auth application-default login` executed beforehand.

### CI/CD Setup
Set up the following GitHub Repository Secrets:
- `GCP_PROJECT_ID`: Your GCP Project ID
- `GCS_BUCKET_NAME`: Your Storage bucket name
- `GCP_SA_EMAIL`: Service Account Email used for Vertex pipelines
- `WIF_PROVIDER`: Workload Identity Provider resource name (e.g., `projects/123/locations/global/workloadIdentityPools/github/providers/my-repo`)

And one GitHub Repository Variable:
- `ENABLE_GCP_DEPLOY`: set to `true` to allow the `build-and-deploy` job to run. Forks or repos without GCP can leave it unset so CI stays green.

### Required IAM roles
The pipeline service account (`GCP_SA_EMAIL`) needs:
- **Vertex AI User** (`roles/aiplatform.user`) — create training jobs, models, endpoints, deployments, monitoring jobs and pipeline jobs.
- **BigQuery Data Viewer** (`roles/bigquery.dataViewer`) and **BigQuery Job User** (`roles/bigquery.jobUser`) — read the training table and run queries.
- **Storage Object Admin** (`roles/storage.objectAdmin`) on the bucket — read/write `model.joblib`, analysis schema YAML and pipeline root artifacts.
- **Artifact Registry Reader** (`roles/artifactregistry.reader`) — pull the training container image.
- **Service Account User** (`roles/iam.serviceAccountUser`) — run Vertex AI workloads as the service account.

### Cost and cleanup
- **The endpoint bills while deployed** (here on `n1-standard-4` with 1 replica), even if it receives no traffic.
- Run `python src/deployment/cleanup.py --project_id YOUR_PROJECT_ID --yes` right after demos to pause/delete matching monitoring jobs, undeploy models, and delete matching endpoints. By default it only targets endpoints with display name `breast-cancer-endpoint` (and monitoring jobs attached to them).
- Set up a **budget alert** in GCP billing for your project.
- **Check current GCP pricing** for Vertex AI Endpoints, Model Monitoring, BigQuery, Cloud Storage and Artifact Registry before running demos.

## Trade-offs and Decisions
- **Vertex AI Endpoints vs Cloud Run:** Endpoint is used rather than Cloud Run for native integration with Vertex AI Model Monitoring and traffic splitting ease. Cloud Run would be preferred if extreme scalability or low-latency scale-to-zero serving was prioritized.
- **Custom Container vs Pre-built:** Using a custom container in `Dockerfile` for training offers full control over dependencies (especially PyArrow/BigQuery client versions) making dependency skew less likely. The serving utilizes Google's pre-built Sklearn CPU container since serving logic is standardized.
- **CI/CD trigger via KFP SDK:** The Python script within the action submits the pipeline. This keeps the orchestration code close to the training code in the repository and provides tighter feedback loops on UI in GitHub Actions without relying on Cloud Build definitions.
