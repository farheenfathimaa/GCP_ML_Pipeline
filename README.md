# GCP MLOps Pipeline

This repository contains an end-to-end Machine Learning pipeline deployed on Google Cloud Platform, utilizing BigQuery, Vertex AI Custom Training, Vertex AI Endpoint, Model Monitoring, and Kubeflow Pipelines, all orchestrated via GitHub Actions CI/CD.

## Architecture

![Architecture Structure](https://cloud.google.com/images/architecture/mlops-continuous-delivery-and-automation-pipelines-in-machine-learning-1.svg)

- **Data Layer:** `src/data/ingest_to_bq.py` loads the Sklearn Breast Cancer dataset into BigQuery.
- **Training Pipeline (`src/training/train.py`):**
  - Reads from BigQuery.
  - Trains a Scikit-Learn `RandomForestClassifier`.
  - Tracks metrics and parameters via Vertex AI Experiments.
  - Uploads the serialized model (`model.joblib`) to Google Cloud Storage.
- **Orchestration (`src/pipeline/pipeline.py`):**
  - Kubeflow Pipeline (KFP) orchestrating:
    1. Custom Training Job (executing the container).
    2. Model upload to Vertex AI Model Registry.
    3. Endpoint creation.
    4. Model deployment to Endpoint.
- **Monitoring (`src/deployment/monitoring.py`):**
  - Configures Vertex AI Model Monitoring to track feature skew and prediction drift against BigQuery baseline.
- **CI/CD (`.github/workflows/mlops-pipeline.yml`):**
  - Using Workload Identity Federation for secure GCP auth.
  - Builds and pushes custom training Docker image to Artifact Registry.
  - Compiles the pipeline.json and submits a PipelineJob to Vertex AI.

## Setup Instructions

### Prerequisites
1. A Google Cloud Project with Billing enabled.
2. Enable APIs: `bigquery.googleapis.com`, `aiplatform.googleapis.com`, `artifactregistry.googleapis.com`, `storage.googleapis.com`.
3. Create a Google Cloud Storage Bucket for pipeline root and model artifacts.
4. Create an Artifact Registry repository (Docker format) named `mlops-docker-repo` in `us-central1`.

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

## Trade-offs and Decisions
- **Vertex AI Endpoints vs Cloud Run:** Endpoint is used rather than Cloud Run for native integration with Vertex AI Model Monitoring and traffic splitting ease. Cloud Run would be preferred if extreme scalability or low-latency scale-to-zero serving was prioritized.
- **Custom Container vs Pre-built:** Using a custom container in `Dockerfile` for training offers full control over dependencies (especially PyArrow/BigQuery client versions) making dependency skew less likely. The serving utilizes Google's pre-built Sklearn CPU container since serving logic is standardized.
- **CI/CD trigger via KFP SDK:** The Python script within the action submits the pipeline. This keeps the orchestration code close to the training code in the repository and provides tighter feedback loops on UI in GitHub Actions without relying on Cloud Build definitions.