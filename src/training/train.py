import argparse
from datetime import datetime, timezone

import joblib
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split


def load_local_data() -> pd.DataFrame:
    """Load the sklearn breast cancer dataset with the same column cleaning as ingest_to_bq.py."""
    data = load_breast_cancer()
    df = pd.DataFrame(data.data, columns=data.feature_names)
    df["target"] = data.target
    # BigQuery column names cannot contain spaces or special characters
    df.columns = [c.replace(" ", "_").replace("(", "").replace(")", "") for c in df.columns]
    return df


def load_data_from_bq(project_id: str, dataset_id: str, table_id: str) -> pd.DataFrame:
    from google.cloud import bigquery

    print(f"Loading data from BigQuery: {project_id}.{dataset_id}.{table_id}")
    client = bigquery.Client(project=project_id)
    query = f"SELECT * FROM `{project_id}.{dataset_id}.{table_id}`"
    df = client.query(query).to_dataframe()
    return df


def train_and_evaluate(df: pd.DataFrame, n_estimators: int, max_depth: int):
    print("Preparing data for training...")
    X = df.drop(columns=["target"])
    y = df["target"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    print(
        f"Training RandomForestClassifier with n_estimators={n_estimators}, max_depth={max_depth}"
    )
    model = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        random_state=42,
    )
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred, average="weighted")

    print(f"Accuracy: {acc:.4f}, F1 Score: {f1:.4f}")
    return model, acc, f1


def save_model_to_gcs(model, bucket_name: str, model_dir: str) -> str:
    from google.cloud import storage

    print("Saving model locally...")
    local_model_path = "model.joblib"
    joblib.dump(model, local_model_path)

    print(f"Uploading model to GCS: gs://{bucket_name}/{model_dir}/{local_model_path}")
    storage_client = storage.Client()
    bucket = storage_client.bucket(bucket_name)
    blob = bucket.blob(f"{model_dir}/{local_model_path}")
    blob.upload_from_filename(local_model_path)
    print("Model uploaded successfully.")
    return local_model_path


def save_model_local(model, output_path: str = "model.joblib") -> str:
    joblib.dump(model, output_path)
    return output_path


def _default_run_name() -> str:
    return "rf-run-" + datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")


def main(args):
    if args.local:
        print("Running in local mode (no GCP services).")
        df = load_local_data()
        model, acc, f1 = train_and_evaluate(df, args.n_estimators, args.max_depth)
        output_path = save_model_local(model, "model.joblib")
        print(f"Model saved to {output_path}")
        print(f"Accuracy: {acc:.4f}")
        print(f"F1 Score: {f1:.4f}")
        return

    from google.cloud import aiplatform

    # Initialize Vertex AI SDK
    aiplatform.init(
        project=args.project_id,
        location=args.region,
        experiment=args.experiment_name,
    )

    run_name = args.run_name or _default_run_name()
    with aiplatform.start_run(run=run_name):
        # Log parameters
        aiplatform.log_params(
            {
                "n_estimators": args.n_estimators,
                "max_depth": args.max_depth,
            }
        )

        # Load data
        df = load_data_from_bq(args.project_id, args.dataset_id, args.table_id)

        # Train model
        model, acc, f1 = train_and_evaluate(df, args.n_estimators, args.max_depth)

        # Log metrics
        aiplatform.log_metrics(
            {
                "accuracy": acc,
                "f1_score": f1,
            }
        )

        # Save model
        save_model_to_gcs(model, args.bucket_name, args.model_dir)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project_id", type=str, default=None)
    parser.add_argument("--region", type=str, default="us-central1")
    parser.add_argument("--dataset_id", type=str, default="mlops_pipeline")
    parser.add_argument("--table_id", type=str, default="breast_cancer")
    parser.add_argument("--bucket_name", type=str, default=None)
    parser.add_argument("--model_dir", type=str, default="models")
    parser.add_argument("--n_estimators", type=int, default=100)
    parser.add_argument("--max_depth", type=int, default=10)
    parser.add_argument("--experiment_name", type=str, default="breast-cancer-classification")
    parser.add_argument("--run_name", type=str, default=None)
    parser.add_argument(
        "--local",
        action="store_true",
        help="Run offline using sklearn's built-in breast cancer dataset (no GCP).",
    )
    return parser


if __name__ == "__main__":
    parser = build_parser()
    args = parser.parse_args()

    if args.run_name is None:
        args.run_name = _default_run_name()

    if not args.local:
        missing = []
        if not args.project_id:
            missing.append("--project_id")
        if not args.bucket_name:
            missing.append("--bucket_name")
        if missing:
            parser.error(
                f"{', '.join(missing)} required unless --local is set"
            )

    main(args)
