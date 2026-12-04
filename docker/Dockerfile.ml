# Image for the Kubeflow pipeline pods (Module 7.2): preprocess, train and evaluate.
# Every component runs our code from /app with the libraries from requirements.txt.
#
# Only code and configs are copied in. Data comes from `dvc pull` at run time, and the
# DagsHub credentials come from a Kubernetes Secret (never baked into the image).
#
# Build it inside Minikube so the cluster can use it without a registry:
#   minikube -p kfp image build -t lahore-smog-ml:0.1 -f docker/Dockerfile.ml .
FROM python:3.11-slim

# git: DVC and train.py's git helpers call it
RUN apt-get update \
    && apt-get install -y --no-install-recommends git \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
# pathspec<0.13: dvc 3.55.2 crashes with pathspec 1.x (cannot import _DIR_MARK)
RUN pip install --no-cache-dir -r requirements.txt "pathspec<0.13"

COPY configs/ configs/
COPY src/ src/
COPY dvc.yaml dvc.lock ./
COPY .dvc/config .dvc/config

# The image has no .git folder, so DVC runs without Git (written to the image's own
# .dvc/config.local; the repo's config.local with the token is never copied)
RUN dvc config --local core.no_scm true
