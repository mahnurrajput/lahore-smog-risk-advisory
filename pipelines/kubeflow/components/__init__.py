"""Kubeflow pipeline components (Module 7.2): preprocess -> train -> evaluate.

Every component runs in the image built from docker/Dockerfile.ml, which has our
code at /app and every library from requirements.txt (kfp included, so KFP does not
pip-install anything at run time).
"""

ML_IMAGE = "lahore-smog-ml:0.1"
APP_DIR = "/app"

# Kubernetes Secret with the DagsHub login, used by both DVC and MLflow.
# Create it once (values from your .env, never committed):
#   kubectl create secret generic dagshub-credentials -n kubeflow \
#     --from-literal=MLFLOW_TRACKING_URI=... \
#     --from-literal=MLFLOW_TRACKING_USERNAME=... \
#     --from-literal=MLFLOW_TRACKING_PASSWORD=...
SECRET_NAME = "dagshub-credentials"
SECRET_ENV_VARS = ["MLFLOW_TRACKING_URI", "MLFLOW_TRACKING_USERNAME", "MLFLOW_TRACKING_PASSWORD"]
