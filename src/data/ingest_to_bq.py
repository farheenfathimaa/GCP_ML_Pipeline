import argparse

import pandas as pd
from google.api_core.exceptions import NotFound
from google.cloud import bigquery
from sklearn.datasets import load_breast_cancer


def ingest_data(project_id: str, dataset_id: str, table_id: str):
    """
    Loads breast cancer dataset and ingests it into BigQuery.
    """
    print("Loading Breast Cancer dataset...")
    data = load_breast_cancer()
    df = pd.DataFrame(data.data, columns=data.feature_names)
    df["target"] = data.target

    # BigQuery column names cannot contain spaces or special characters
    df.columns = [c.replace(" ", "_").replace("(", "").replace(")", "") for c in df.columns]

    print(f"Dataset shape: {df.shape}")

    client = bigquery.Client(project=project_id)

    # Create dataset if it doesn't exist
    dataset_ref = f"{project_id}.{dataset_id}"
    try:
        client.get_dataset(dataset_ref)
        print(f"Dataset {dataset_id} already exists.")
    except NotFound:
        print(f"Creating dataset {dataset_id}...")
        dataset = bigquery.Dataset(dataset_ref)
        dataset.location = "US"
        client.create_dataset(dataset, exists_ok=True)

    table_ref = f"{project_id}.{dataset_id}.{table_id}"

    job_config = bigquery.LoadJobConfig(
        write_disposition="WRITE_TRUNCATE",
    )

    print(f"Uploading data to BigQuery table {project_id}.{dataset_id}.{table_id}...")
    job = client.load_table_from_dataframe(df, table_ref, job_config=job_config)
    job.result()  # Wait for the job to complete

    print(
        f"Successfully loaded {job.output_rows} rows into {project_id}.{dataset_id}.{table_id}."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--project_id", required=True, type=str, help="GCP Project ID")
    parser.add_argument(
        "--dataset_id", type=str, default="mlops_pipeline", help="BigQuery Dataset ID"
    )
    parser.add_argument("--table_id", type=str, default="breast_cancer", help="BigQuery Table ID")

    args = parser.parse_args()
    ingest_data(args.project_id, args.dataset_id, args.table_id)
