# Kubeflow Pipelines on Minikube (Module 7.2)

How to run the training pipeline (`preprocess -> train -> evaluate`) locally.
Code: `pipelines/kubeflow/`, image: `docker/Dockerfile.ml`.

## 1. Minikube cluster

KFP needs more memory than Minikube's default (4 GB / 2 CPUs). Use a separate profile:

```bash
minikube start -p kfp --driver=docker --memory=6144 --cpus=4 --disk-size=30g
```

(Docker Desktop needs at least ~8 GB of memory. Stop the Airflow container first.)

## 2. Install standalone KFP 2.18.3

**Why 2.18.3 and not 2.2.0 (the backend released with our `kfp==2.8.0` SDK):** the
images of older KFP releases are gone. `gcr.io/ml-pipeline/*` was shut down, and MinIO
(KFP's artifact store up to ~2.14) no longer publishes public images on any registry.
KFP 2.15+ uses images from `ghcr.io` and SeaweedFS instead of MinIO, so every image still
pulls. A newer 2.x backend runs pipelines compiled with the 2.8 SDK.

```bash
export PIPELINE_VERSION=2.18.3
kubectl apply -k "github.com/kubeflow/pipelines/manifests/kustomize/cluster-scoped-resources?ref=$PIPELINE_VERSION"
kubectl wait --for condition=established --timeout=60s crd/applications.app.k8s.io
kubectl apply -k "github.com/kubeflow/pipelines/manifests/kustomize/env/platform-agnostic?ref=$PIPELINE_VERSION"
kubectl wait --for=condition=available --timeout=1800s deployment --all -n kubeflow
```

The first install downloads a lot of images (can take 30+ minutes on a slow connection).

**If `kubectl apply -k` times out fetching from GitHub** ("hit 27s timeout running git fetch"):
clone the manifests yourself and apply the local folders instead:

```bash
git clone --depth 1 --branch 2.18.3 --filter=blob:none --sparse https://github.com/kubeflow/pipelines kfp-src
cd kfp-src && git sparse-checkout set manifests/kustomize
```

KFP 2.18.3 also pulls Argo manifests from GitHub (`third-party/argo/**/kustomization.yaml`,
`ref=v4.1.7`). Clone `https://github.com/argoproj/argo-workflows` at `v4.1.7` the same way
(sparse: `manifests`) and replace those URLs with **relative** paths to the local clone.

**If pods show `ImagePullBackOff` with "no such host":** that is a DNS hiccup inside
Minikube, not a missing image. Delete the pod so it retries at once:
`kubectl delete pod -n kubeflow <pod>`.

## 3. Open the UI and smoke-test

```bash
kubectl port-forward -n kubeflow svc/ml-pipeline-ui 8888:80     # UI: http://localhost:8888
python -m pipelines.kubeflow.smoke_test                         # one-step hello pipeline
```

## 4. DagsHub login as a Kubernetes Secret

DVC and MLflow use the same DagsHub user + token. The pods read them from a Secret
(never from the image or from Git). Use the values from your `.env`:

```bash
kubectl create secret generic dagshub-credentials -n kubeflow \
  --from-literal=MLFLOW_TRACKING_URI=... \
  --from-literal=MLFLOW_TRACKING_USERNAME=... \
  --from-literal=MLFLOW_TRACKING_PASSWORD=...
```

## 5. Build the pipeline image and load it into Minikube

```bash
docker build -t lahore-smog-ml:0.1 -f docker/Dockerfile.ml .
minikube -p kfp image load lahore-smog-ml:0.1
```

Rebuild + reload after changing code, configs or `dvc.lock` (the preprocess step checks
that the image's `dvc.lock` matches the `dvc_hash` the run was started with).

## 6. Compile and run the training pipeline

```bash
python -m pipelines.kubeflow.pipeline_definition     # -> pipelines/kubeflow/compiled_pipeline.yaml
python -m pipelines.kubeflow.run_pipeline            # submits it with git_commit + dvc_hash
```

From the Airflow container (retraining DAG, Module 7.3) use
`--host http://host.docker.internal:8888`.

Each run: preprocess (`dvc pull`, Feast offline store, time split) -> train (baseline,
XGBoost and the tuning grid, all logged to MLflow with `pipeline_git_commit` /
`pipeline_dvc_hash` tags) -> evaluate (`src/models/evaluate.py`: quality gate, register +
`@champion` only if it passes). A failed gate is not a failed run: the old champion stays.
