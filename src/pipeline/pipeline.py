import os
import sys
from kfp import dsl
from kfp import compiler
from google_cloud_pipeline_components.v1.model import ModelUploadOp
from google_cloud_pipeline_components.v1.endpoint import EndpointCreateOp, ModelDeployOp
from google_cloud_pipeline_components.types import artifact_types

# Extract compile-time variables from sys.argv if present
COMPILE_PROJECT_ID = "YOUR_PROJECT_ID"
COMPILE_REGION = "us-central1"

if "--project_id" in sys.argv:
    COMPILE_PROJECT_ID = sys.argv[sys.argv.index("--project_id") + 1]
if "--region" in sys.argv:
    COMPILE_REGION = sys.argv[sys.argv.index("--region") + 1]

CONTAINER_URI = f"{COMPILE_REGION}-docker.pkg.dev/{COMPILE_PROJECT_ID}/mlops-docker-repo/rf-classifier:latest"

@dsl.container_component
def train_model_step(
    project_id: str,
    region: str,
    dataset_id: str,
    table_id: str,
    bucket_name: str,
    model_dir: str,
):
    return dsl.ContainerSpec(
        image=CONTAINER_URI,
        command=["python", "src/training/train.py"],
        args=[
            "--project_id", project_id,
            "--region", region,
            "--dataset_id", dataset_id,
            "--table_id", table_id,
            "--bucket_name", bucket_name,
            "--model_dir", model_dir
        ]
    )

@dsl.pipeline(
    name="breast-cancer-rf-pipeline",
    description="Pipeline that trains and deploys a Random Forest model on Vertex AI."
)
def pipeline(
    project_id: str,
    region: str,
    bucket_name: str,
    dataset_id: str = "mlops_pipeline",
    table_id: str = "breast_cancer",
    model_dir: str = "models",
):
    train_task = train_model_step(
        project_id=project_id,
        region=region,
        dataset_id=dataset_id,
        table_id=table_id,
        bucket_name=bucket_name,
        model_dir=model_dir
    )

    serving_image_uri = "us-docker.pkg.dev/vertex-ai/prediction/sklearn-cpu.1-0:latest"
    artifact_uri = f"gs://{bucket_name}/{model_dir}/"

    importer_task = dsl.importer(
        artifact_uri=artifact_uri,
        artifact_class=artifact_types.UnmanagedContainerModel,
        metadata={"containerSpec": {"imageUri": serving_image_uri}},
    ).after(train_task)

    upload_model_task = ModelUploadOp(
        project=project_id,
        location=region,
        display_name="breast-cancer-rf-model",
        unmanaged_container_model=importer_task.output,
    )

    create_endpoint_task = EndpointCreateOp(
        project=project_id,
        location=region,
        display_name="breast-cancer-endpoint",
    )

    deploy_model_task = ModelDeployOp(
        model=upload_model_task.outputs["model"],
        endpoint=create_endpoint_task.outputs["endpoint"],
        dedicated_resources_machine_type="n1-standard-4",
        dedicated_resources_min_replica_count=1,
        dedicated_resources_max_replica_count=1,
    )

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--project_id", required=True)
    parser.add_argument("--region", default="us-central1")
    parser.add_argument("--bucket_name", required=True)
    parser.add_argument("--output", default="pipeline.json", help="Path to save the compiled pipeline")
    args = parser.parse_args()

    compiler.Compiler().compile(
        pipeline_func=pipeline,
        package_path=args.output
    )
    print(f"Compiled pipeline saved to {args.output}")
