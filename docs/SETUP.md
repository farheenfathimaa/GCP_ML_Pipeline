# GCP + GitHub Actions Setup

Replace all placeholders (`YOUR_PROJECT_ID`, `YOUR_GITHUB_USER`, `YOUR_REPO`, `YOUR_BUCKET_NAME`, `YOUR_NOTIFICATION_EMAIL`) before running. Do not commit real credentials or identifiers.

## 1. Set environment variables

```bash
export PROJECT_ID="YOUR_PROJECT_ID"
export REGION="us-central1"
export BUCKET_NAME="YOUR_BUCKET_NAME"   # globally unique GCS bucket name
export SA_NAME="mlops-pipeline-sa"
export SA_EMAIL="${SA_NAME}@${PROJECT_ID}.iam.gserviceaccount.com"
export POOL_ID="github-pool"
export PROVIDER_ID="github-provider"
export GITHUB_USER="YOUR_GITHUB_USER"
export GITHUB_REPO="YOUR_REPO"

gcloud config set project "${PROJECT_ID}"
```

## 2. Enable APIs

```bash
gcloud services enable \
  bigquery.googleapis.com \
  aiplatform.googleapis.com \
  artifactregistry.googleapis.com \
  storage.googleapis.com \
  iam.googleapis.com \
  iamcredentials.googleapis.com \
  cloudresourcemanager.googleapis.com
```

## 3. Create the GCS bucket and Artifact Registry repository

```bash
gcloud storage buckets create "gs://${BUCKET_NAME}" \
  --location="${REGION}" \
  --uniform-bucket-level-access

gcloud artifacts repositories create mlops-docker-repo \
  --repository-format=docker \
  --location="${REGION}" \
  --description="Training images for the breast cancer MLOps pipeline"
```

The training image URI built by CI is:
`us-central1-docker.pkg.dev/YOUR_PROJECT_ID/mlops-docker-repo/rf-classifier:latest`

## 4. Create the pipeline service account and grant IAM roles

```bash
gcloud iam service-accounts create "${SA_NAME}" \
  --display-name="Vertex AI MLOps Pipeline Service Account"

gcloud projects add-iam-policy-binding "${PROJECT_ID}" \
  --member="serviceAccount:${SA_EMAIL}" \
  --role="roles/aiplatform.user"

gcloud projects add-iam-policy-binding "${PROJECT_ID}" \
  --member="serviceAccount:${SA_EMAIL}" \
  --role="roles/bigquery.dataViewer"

gcloud projects add-iam-policy-binding "${PROJECT_ID}" \
  --member="serviceAccount:${SA_EMAIL}" \
  --role="roles/bigquery.jobUser"

gcloud storage buckets add-iam-policy-binding "gs://${BUCKET_NAME}" \
  --member="serviceAccount:${SA_EMAIL}" \
  --role="roles/storage.objectAdmin"

gcloud projects add-iam-policy-binding "${PROJECT_ID}" \
  --member="serviceAccount:${SA_EMAIL}" \
  --role="roles/artifactregistry.reader"

gcloud projects add-iam-policy-binding "${PROJECT_ID}" \
  --member="serviceAccount:${SA_EMAIL}" \
  --role="roles/iam.serviceAccountUser"
```

Role summary:
- **Vertex AI User** (`roles/aiplatform.user`)
- **BigQuery Data Viewer** (`roles/bigquery.dataViewer`) and **BigQuery Job User** (`roles/bigquery.jobUser`)
- **Storage Object Admin** (`roles/storage.objectAdmin`) on the bucket
- **Artifact Registry Reader** (`roles/artifactregistry.reader`)
- **Service Account User** (`roles/iam.serviceAccountUser`)

## 5. Create Workload Identity Federation for GitHub Actions

Restrict the provider to **this repository only** with an attribute condition on the repo name:

```bash
PROJECT_NUMBER="$(gcloud projects describe "${PROJECT_ID}" --format='value(projectNumber)')"

gcloud iam workload-identity-pools create "${POOL_ID}" \
  --location="global" \
  --display-name="GitHub Actions pool"

gcloud iam workload-identity-pools providers create-oidc "${PROVIDER_ID}" \
  --location="global" \
  --workload-identity-pool="${POOL_ID}" \
  --issuer-uri="https://token.actions.githubusercontent.com" \
  --attribute-mapping="google.subject=assertion.sub,attribute.repository=assertion.repository" \
  --attribute-condition="attribute.repository=='${GITHUB_USER}/${GITHUB_REPO}'"

# Let GitHub Actions from this repo impersonate the pipeline service account
gcloud iam service-accounts add-iam-policy-binding "${SA_EMAIL}" \
  --role="roles/iam.workloadIdentityUser" \
  --member="principalSet://iam.googleapis.com/projects/${PROJECT_NUMBER}/locations/global/workloadIdentityPools/${POOL_ID}/attribute.repository/${GITHUB_USER}/${GITHUB_REPO}"
```

Show the provider resource name to use as `WIF_PROVIDER`:

```bash
gcloud iam workload-identity-pools providers describe "${PROVIDER_ID}" \
  --location="global" \
  --workload-identity-pool="${POOL_ID}" \
  --format='value(name)'
```

## 6. Configure GitHub repository secrets and variable

In your GitHub repository, go to **Settings → Secrets and variables → Actions**:

**Secrets** (four):
- `GCP_PROJECT_ID` — `YOUR_PROJECT_ID`
- `GCS_BUCKET_NAME` — `YOUR_BUCKET_NAME`
- `GCP_SA_EMAIL` — `YOUR_PROJECT_ID` service account email (`mlops-pipeline-sa@YOUR_PROJECT_ID.iam.gserviceaccount.com`)
- `WIF_PROVIDER` — full provider resource name from step 5 (`projects/YOUR_PROJECT_NUMBER/locations/global/workloadIdentityPools/github-pool/providers/github-provider`)

**Repository variable**:
- `ENABLE_GCP_DEPLOY` — set to `true` to enable the `build-and-deploy` job. Leave unset/false on forks or repos without GCP so CI stays green.

## 7. Ingest the dataset once

```bash
gcloud auth application-default login
python src/data/ingest_to_bq.py --project_id "${PROJECT_ID}"
```

## 8. Optional: Monitoring and cleanup

After deploying an endpoint (`deploy=true` via `workflow_dispatch`):

```bash
python src/deployment/monitoring.py \
  --project_id "${PROJECT_ID}" \
  --region "${REGION}" \
  --endpoint_id YOUR_ENDPOINT_ID \
  --bq_uri "bq://${PROJECT_ID}.mlops_pipeline.breast_cancer" \
  --email YOUR_NOTIFICATION_EMAIL \
  --bucket_name "${BUCKET_NAME}" \
  --monitor_interval_hours 1 \
  --skew_features mean_radius,mean_texture
```

The first analysis runs after one monitoring interval and needs prediction traffic.

After demos, delete billable resources:

```bash
python src/deployment/cleanup.py --project_id "${PROJECT_ID}" --yes
```
