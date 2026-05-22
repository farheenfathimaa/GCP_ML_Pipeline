import argparse
from google.cloud import aiplatform

def create_monitoring_job(
    project_id: str,
    region: str,
    endpoint_id: str,
    bq_uri: str,
    email: str
):
    aiplatform.init(project=project_id, location=region)
    
    # Specify the objective config for prediction drift & skew
    objective_config = aiplatform.model_monitoring.ObjectiveConfig(
        skew_detection_config=aiplatform.model_monitoring.SkewDetectionConfig(
            data_source=bq_uri,
            skew_thresholds={"mean_radius": 0.05, "mean_texture": 0.05},
            target_field="target",
            data_format="bq"
        ),
        drift_detection_config=aiplatform.model_monitoring.DriftDetectionConfig(
            drift_thresholds={"mean_radius": 0.05, "mean_texture": 0.05}
        )
    )
    
    # Create the ModelDeploymentMonitoringJob
    monitoring_job = aiplatform.ModelDeploymentMonitoringJob.create(
        display_name="breast-cancer-model-monitoring",
        project=project_id,
        location=region,
        endpoint=endpoint_id,
        logging_sampling_strategy=aiplatform.model_monitoring.RandomSampleConfig(sample_rate=0.8),
        schedule_config=aiplatform.model_monitoring.ScheduleConfig(monitor_interval=24), # 24 hours
        objective_configs=objective_config,
        emails=[email]
    )
    print(f"Created Monitoring Job: {monitoring_job.resource_name}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--project_id", required=True)
    parser.add_argument("--region", default="us-central1")
    parser.add_argument("--endpoint_id", required=True)
    parser.add_argument("--bq_uri", required=True, help="bq://project.dataset.table")
    parser.add_argument("--email", required=True)
    args = parser.parse_args()
    
    create_monitoring_job(
        args.project_id, args.region, args.endpoint_id, args.bq_uri, args.email
    )
