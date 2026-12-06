# BentoML serving path (Module 8.4)

`src/serving/bentoml_service.py` serves the same model with the same contract as the Flask
API (Section 5 of the project plan): `GET /health`, `GET /model-info`, `POST /predict`, and
`{"error": "<message>"}` for errors. It calls the Flask app's validation and response
functions, so both give the same answers. BentoML also adds its own endpoints, such as
`/livez`, `/readyz` and `/metrics`.

## How the model version is chosen

- When the service starts it loads `models:/lahore-smog-risk@champion` from DagsHub MLflow
  (`src/serving/model_loader.py`). The model is not stored inside the bento or the image.
- `model_version` in every response and log line is the version that was loaded.
- Moving `@champion` (promotion or rollback) changes nothing in a running service.
  Restart the container to load the new version.
- The bento tag (for example `lahore-smog-risk:qznt64hq76rhstgx`) identifies the **code**,
  not the model.

## Build and run

The `MLFLOW_*` values must be in `.env`. They are never copied into the bento or the image.

```bash
bentoml serve src.serving.bentoml_service:SmogRiskService --port 3001    # without Docker

bentoml build                                                            # uses bentofile.yaml
bentoml containerize lahore-smog-risk:latest -t lahore-smog-bento:0.1    # Linux / WSL2
docker run --rm --env-file .env -p 3001:3000 lahore-smog-bento:0.1
```

Port 3001 is used because Grafana has port 3000 in Docker Compose.

### Windows
`bentoml containerize` 1.3.5 fails on Windows with `NotImplementedError`. Use WSL2, or build
the Dockerfile that `bentoml build` generated (PowerShell):

```powershell
$bento = bentoml get lahore-smog-risk:latest -o path
docker build -f "$bento/env/docker/Dockerfile" -t lahore-smog-bento:0.1 $bento
```

### Workarounds in the build
- `docker/bentoml.Dockerfile.j2`: BentoML 1.3.5 installs the latest `uv`, which breaks its
  image build. The template installs a pinned `uv` instead.
- `lock_packages: false` in `bentofile.yaml`: the image installs the pins in
  `requirements.txt`, not a lock file made on the build machine.
- `litestar==2.12.1` in `requirements.txt`: a newer `litestar` (needed by `evidently`)
  installs `multipart`, which stops `bentoml` from importing.
- On Python 3.12, `bentoml` also needs `setuptools<81`. The project uses Python 3.11.

## How the image goes through CI/CD

- **CI** (`.github/workflows/ci.yml`) runs on every push and pull request: ruff, then pytest,
  including the BentoML `/predict` test in `tests/test_api.py`.
- CI builds only the Flask image (`docker/Dockerfile.api`). It does **not** build the BentoML
  image.
- The BentoML image is built and run by hand, for the demonstration. It is **not** pushed to
  ECR or deployed to ECS. The deployed API is the Flask image.
