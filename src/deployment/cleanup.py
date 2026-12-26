import argparse
import sys

from google.cloud import aiplatform


def _confirm(prompt: str, assume_yes: bool) -> bool:
    if assume_yes:
        return True
    answer = input(f"{prompt} [y/N]: ").strip().lower()
    return answer in {"y", "yes"}


def list_matching_endpoints(project_id: str, region: str, endpoint_display_name: str):
    endpoints = aiplatform.Endpoint.list(
        filter=f'display_name="{endpoint_display_name}"',
        project=project_id,
        location=region,
    )
    # Defensive exact-match filter (never touch non-matching display names).
    return [ep for ep in endpoints if ep.display_name == endpoint_display_name]


def list_matching_monitoring_jobs(project_id: str, region: str, endpoint_resource_names: set[str]):
    jobs = aiplatform.ModelDeploymentMonitoringJob.list(project=project_id, location=region)
    matched = []
    for job in jobs:
        endpoint = getattr(job, "endpoint", None)
        endpoint_name = (
            endpoint if isinstance(endpoint, str) else getattr(endpoint, "resource_name", None)
        )
        if endpoint_name in endpoint_resource_names:
            matched.append(job)
    return matched


def pause_and_delete_monitoring_jobs(jobs, assume_yes: bool) -> None:
    if not jobs:
        print("No matching monitoring jobs found.")
        return

    print("\nMonitoring jobs to delete (associated with matched endpoints):")
    for job in jobs:
        state = getattr(job.gca_resource, "state", "UNKNOWN")
        print(f"  - {job.resource_name} (display_name={job.display_name}, state={state})")

    if not _confirm("Pause and delete these monitoring jobs?", assume_yes):
        print("Skipped monitoring job deletion.")
        return

    for job in jobs:
        print(f"Pausing monitoring job: {job.resource_name}")
        try:
            job.pause()
            print(f"  Paused: {job.resource_name}")
        except Exception as exc:  # noqa: BLE001
            print(f"  Pause skipped/failed for {job.resource_name}: {exc}")

        print(f"Deleting monitoring job: {job.resource_name}")
        job.delete()
        print(f"  Deleted: {job.resource_name}")


def undeploy_and_delete_endpoints(endpoints, assume_yes: bool) -> None:
    if not endpoints:
        print("No matching endpoints found.")
        return

    print("\nEndpoints to undeploy and delete:")
    for ep in endpoints:
        deployed = getattr(ep.gca_resource, "deployed_models", [])
        model_ids = [m.id for m in deployed] if deployed else []
        print(
            f"  - {ep.resource_name} "
            f"(display_name={ep.display_name}, deployed_model_ids={model_ids})"
        )

    if not _confirm("Undeploy all models and delete these endpoints?", assume_yes):
        print("Skipped endpoint deletion.")
        return

    for ep in endpoints:
        # Refresh endpoint details to get deployed models.
        ep_full = aiplatform.Endpoint(ep.resource_name)
        deployed_models = list(getattr(ep_full.gca_resource, "deployed_models", []))
        if not deployed_models:
            print(f"No deployed models on {ep_full.resource_name}")
        for deployed_model in deployed_models:
            deployed_model_id = deployed_model.id
            print(
                f"Undeploying model {deployed_model_id} from endpoint {ep_full.resource_name}..."
            )
            ep_full.undeploy(deployed_model_id=deployed_model_id, sync=True)
            print(f"  Undeployed: {deployed_model_id}")

        print(f"Deleting endpoint: {ep_full.resource_name}")
        ep_full.delete(sync=True)
        print(f"  Deleted: {ep_full.resource_name}")


def cleanup(
    project_id: str,
    region: str,
    endpoint_display_name: str = "breast-cancer-endpoint",
    assume_yes: bool = False,
) -> None:
    aiplatform.init(project=project_id, location=region)

    endpoints = list_matching_endpoints(project_id, region, endpoint_display_name)
    endpoint_names = {ep.resource_name for ep in endpoints}

    print(f"Matched endpoints (display_name='{endpoint_display_name}'):")
    if endpoints:
        for ep in endpoints:
            print(f"  - {ep.resource_name}")
    else:
        print("  (none)")

    monitoring_jobs = list_matching_monitoring_jobs(project_id, region, endpoint_names)
    print("\nMatched monitoring jobs (attached to matched endpoints):")
    if monitoring_jobs:
        for job in monitoring_jobs:
            print(f"  - {job.resource_name} (display_name={job.display_name})")
    else:
        print("  (none)")

    if not endpoints and not monitoring_jobs:
        print("\nNothing to clean up.")
        return

    # Pause/delete monitoring jobs first (they reference endpoints).
    pause_and_delete_monitoring_jobs(monitoring_jobs, assume_yes=assume_yes)
    undeploy_and_delete_endpoints(endpoints, assume_yes=assume_yes)
    print("\nCleanup complete.")


def main():
    parser = argparse.ArgumentParser(
        description="Clean up Vertex AI demo resources by display name."
    )
    parser.add_argument("--project_id", required=True)
    parser.add_argument("--region", default="us-central1")
    parser.add_argument(
        "--endpoint_display_name",
        default="breast-cancer-endpoint",
        help="Only endpoints with this exact display name are targeted.",
    )
    parser.add_argument("--yes", action="store_true", help="Skip confirmation prompts.")
    args = parser.parse_args()

    cleanup(
        project_id=args.project_id,
        region=args.region,
        endpoint_display_name=args.endpoint_display_name,
        assume_yes=args.yes,
    )


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nAborted.")
        sys.exit(1)
