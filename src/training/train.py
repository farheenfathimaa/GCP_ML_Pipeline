import argparse
import os
import joblib
from google.cloud import bigquery
from google.cloud import storage
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score
from google.cloud import aiplatform

def load_data_from_bq(project_id: str, dataset_id: str, table_id: str):
    print(f"Loading data from BigQuery: {project_id}.{dataset_id}.{table_id}")
    client = bigquery.Client(project=project_id)
    query = f"SELECT * FROM `{project_id}.{dataset_id}.{table_id}`"
    df = client.query(query).to_dataframe()
    return df

def train_and_evaluate(df, n_estimators, max_depth):
    print("Preparing data for training...")
    X = df.drop(columns=['target'])
    y = df['target']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    print(f"Training RandomForestClassifier with n_estimators={n_estimators}, max_depth={max_depth}")
    model = RandomForestClassifier(
        n_estimators=n_estimators, 
        max_depth=max_depth,
        random_state=42
    )
    model.fit(X_train, y_train)
    
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred, average='weighted')
    
    print(f"Accuracy: {acc:.4f}, F1 Score: {f1:.4f}")
    return model, acc, f1

def save_model(model, bucket_name: str, model_dir: str):
    print("Saving model locally...")
    local_model_path = "model.joblib"
    joblib.dump(model, local_model_path)
    
    print(f"Uploading model to GCS: gs://{bucket_name}/{model_dir}/{local_model_path}")
    storage_client = storage.Client()
    bucket = storage_client.bucket(bucket_name)
    blob = bucket.blob(f"{model_dir}/{local_model_path}")
    blob.upload_from_filename(local_model_path)
    print("Model uploaded successfully.")

def main(args):
    # Initialize Vertex AI SDK
    aiplatform.init(
        project=args.project_id, 
        location=args.region,
        experiment=args.experiment_name
    )
    
    with aiplatform.start_run(run=args.run_name):
        # Log parameters
        aiplatform.log_params({
            "n_estimators": args.n_estimators,
            "max_depth": args.max_depth
        })
        
        # Load data
        df = load_data_from_bq(args.project_id, args.dataset_id, args.table_id)
        
        # Train model
        model, acc, f1 = train_and_evaluate(df, args.n_estimators, args.max_depth)
        
        # Log metrics
        aiplatform.log_metrics({
            "accuracy": acc,
            "f1_score": f1
        })
        
        # Save model
        save_model(model, args.bucket_name, args.model_dir)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--project_id", required=True, type=str)
    parser.add_argument("--region", type=str, default="us-central1")
    parser.add_argument("--dataset_id", type=str, default="mlops_pipeline")
    parser.add_argument("--table_id", type=str, default="breast_cancer")
    parser.add_argument("--bucket_name", required=True, type=str)
    parser.add_argument("--model_dir", type=str, default="models")
    parser.add_argument("--n_estimators", type=int, default=100)
    parser.add_argument("--max_depth", type=int, default=10)
    parser.add_argument("--experiment_name", type=str, default="breast-cancer-classification")
    parser.add_argument("--run_name", type=str, default="rf-run-1")
    
    args = parser.parse_args()
    main(args)
