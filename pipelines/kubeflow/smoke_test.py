"""Smoke test for Kubeflow Pipelines on Minikube (Module 7.2).

Submits a one-step "hello" pipeline (plain python:3.11-slim image, no project code,
no secrets) and waits for it to finish. If this succeeds, KFP can schedule pods,
run them and store their outputs. Setup steps: docs/kubeflow_setup.md.

Run from the repo root, with the KFP UI/API port-forwarded:
    kubectl port-forward -n kubeflow svc/ml-pipeline-ui 8888:80
    python -m pipelines.kubeflow.smoke_test
"""

import argparse
import os

import kfp
from kfp import dsl

DEFAULT_HOST = "http://localhost:8888"


@dsl.component(base_image="python:3.11-slim")
def say_hello(name: str) -> str:
    message = f"Hello, {name}! KFP is running."
    print(message)
    return message


@dsl.pipeline(name="kfp-smoke-test", description="One-step pipeline that proves KFP works")
def smoke_test_pipeline(name: str = "Lahore smog risk"):
    say_hello(name=name).set_caching_options(False)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--host", default=os.environ.get("KFP_HOST", DEFAULT_HOST))
    parser.add_argument("--timeout", type=int, default=600, help="seconds to wait for the run")
    args = parser.parse_args()

    client = kfp.Client(host=args.host)
    run = client.create_run_from_pipeline_func(smoke_test_pipeline, arguments={}, run_name="smoke-test")
    print(f"Submitted run {run.run_id}, waiting...")
    result = client.wait_for_run_completion(run.run_id, timeout=args.timeout)
    print(f"Run {run.run_id} finished: {result.state}")
    if result.state != "SUCCEEDED":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
