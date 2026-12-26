import argparse

from google.cloud import aiplatform, storage

# Feature columns in the same order as the training data (sklearn breast cancer dataset
# with spaces/parentheses replaced by underscores, matching src/data/ingest_to_bq.py).
FEATURE_COLUMNS = [
    "mean_radius",
    "mean_texture",
    "mean_perimeter",
    "mean_area",
    "mean_smoothness",
    "mean_compactness",
    "mean_concavity",
    "mean_concave_points",
    "mean_symmetry",
    "mean_fractal_dimension",
    "radius_error",
    "texture_error",
    "perimeter_error",
    "area_error",
    "smoothness_error",
    "compactness_error",
    "concavity_error",
    "concave_points_error",
    "symmetry_error",
    "fractal_dimension_error",
    "worst_radius",
    "worst_texture",
    "worst_perimeter",
    "worst_area",
    "worst_smoothness",
    "worst_compactness",
    "worst_concavity",
    "worst_concave_points",
    "worst_symmetry",
    "worst_fractal_dimension",
]


def build_analysis_schema(feature_columns: list[str]) -> dict:
    """Build an analysis instance schema for list-based sklearn predictions."""
    return {
        "type": "object",
        "properties": {name: {"type": "number"} for name in feature_columns},
    }


def schema_to_yaml(schema: dict) -> str:
    """Serialize the schema to YAML without requiring PyYAML."""
    lines = ["type: object", "properties:"]
    for name, props in schema.get("properties", {}).items():
        lines.append(f"  {name}:")
        lines.append(f"    type: {props['type']}")
    return "\n".join(lines) + "\n"


def upload_schema_to_gcs(bucket_name: str, schema: dict, blob_name: str) -> str:
    """Upload the analysis schema YAML to GCS and return its gs:// URI."""
    content = schema_to_yaml(schema)
    client = storage.Client()
    bucket = client.bucket(bucket_name)
    blob = bucket.blob(blob_name)
    blob.upload_from_string(content, content_type="application/x-yaml")
    uri = f"gs://{bucket_name}/{blob_name}"
    print(f"Uploaded analysis schema to {uri}")
    return uri


def _parse_feature_list(value: str) -> list[str]:
    features = [item.strip() for item in value.split(",") if item.strip()]
    if not features:
        raise ValueError("At least one feature must be provided")
    return features


def create_monitoring_job(
    project_id: str,
    region: str,
    endpoint_id: str,
    bq_uri: str,
    email: str,
    bucket_name: str,
    monitor_interval_hours: int = 24,
    skew_features: list[str] | None = None,
):
    if skew_features is None:
        skew_features = ["mean_radius", "mean_texture"]

    aiplatform.init(project=project_id, location=region)

    schema = build_analysis_schema(FEATURE_COLUMNS)
    analysis_instance_schema_uri = upload_schema_to_gcs(
        bucket_name=bucket_name,
        schema=schema,
        blob_name="monitoring/analysis_schema.yaml",
    )

    thresholds = {name: 0.05 for name in skew_features}

    # Specify the objective config for prediction drift & skew
    objective_config = aiplatform.model_monitoring.ObjectiveConfig(
        skew_detection_config=aiplatform.model_monitoring.SkewDetectionConfig(
            data_source=bq_uri,
            skew_thresholds=thresholds,
            target_field="target",
            data_format="bq",
        ),
        drift_detection_config=aiplatform.model_monitoring.DriftDetectionConfig(
            drift_thresholds=thresholds,
        ),
    )

    # Create the ModelDeploymentMonitoringJob
    monitoring_job = aiplatform.ModelDeploymentMonitoringJob.create(
        display_name="breast-cancer-model-monitoring",
        project=project_id,
        location=region,
        endpoint=endpoint_id,
        logging_sampling_strategy=aiplatform.model_monitoring.RandomSampleConfig(
            sample_rate=0.8
        ),
        schedule_config=aiplatform.model_monitoring.ScheduleConfig(
            monitor_interval=monitor_interval_hours
        ),
        objective_configs=objective_config,
        emails=[email],
        analysis_instance_schema_uri=analysis_instance_schema_uri,
    )
    print(f"Created Monitoring Job: {monitoring_job.resource_name}")
    print(
        f"Note: the first analysis runs after one monitoring interval "
        f"({monitor_interval_hours} hour(s)) and needs prediction traffic."
    )
    return monitoring_job


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--project_id", required=True)
    parser.add_argument("--region", default="us-central1")
    parser.add_argument("--endpoint_id", required=True)
    parser.add_argument("--bq_uri", required=True, help="bq://project.dataset.table")
    parser.add_argument("--email", required=True)
    parser.add_argument("--bucket_name", required=True, help="GCS bucket for monitoring artifacts")
    parser.add_argument(
        "--monitor_interval_hours",
        type=int,
        default=24,
        help="Monitoring interval in hours (default: 24; use 1 for demos)",
    )
    parser.add_argument(
        "--skew_features",
        type=str,
        default="mean_radius,mean_texture",
        help=(
            "Comma-separated feature names for skew/drift thresholds "
            "(default: mean_radius,mean_texture)"
        ),
    )
    args = parser.parse_args()

    create_monitoring_job(
        project_id=args.project_id,
        region=args.region,
        endpoint_id=args.endpoint_id,
        bq_uri=args.bq_uri,
        email=args.email,
        bucket_name=args.bucket_name,
        monitor_interval_hours=args.monitor_interval_hours,
        skew_features=_parse_feature_list(args.skew_features),
    )
