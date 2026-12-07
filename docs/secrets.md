# Secrets (Module 11.2)

Rule: **no credential is ever written in Git, an image, a screenshot or a chat.** Only the names are in the repository.
Real values live in exactly three places, depending on where the code runs.

| Where code runs | Where the values are stored |
|---|---|
| Your laptop and Docker Compose | `.env` (git-ignored) and `.dvc/config.local` (git-ignored) |
| GitHub Actions (CI/CD) | GitHub Secrets |
| AWS ECS and Kubernetes | AWS Secrets Manager (ECS) and a Kubernetes Secret (Minikube, Kubeflow) |

## List of secret names

| Name | Used for | Stored in |
|---|---|---|
| `OPENAQ_API_KEY` | OpenAQ API | `.env`, GitHub Secrets, Airflow (reads `.env`) |
| `MLFLOW_TRACKING_URI` | DagsHub MLflow URL | `.env`, GitHub Secrets, Secrets Manager, K8s Secret |
| `MLFLOW_TRACKING_USERNAME` | DagsHub username | same as above |
| `MLFLOW_TRACKING_PASSWORD` | DagsHub token (also used for DVC) | same as above |
| `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, `AWS_REGION` | AWS access for `smog-deployer` | `.env`, GitHub Secrets |
| `APP_ENV` | `dev` or `prod` (not secret) | Docker Compose sets `dev`; the ECS task definition sets `prod` |

`.env.example` lists these names with empty values. Copy it to `.env` and fill it in.

## Named secret objects

| Object | Holds | Created in |
|---|---|---|
| AWS Secrets Manager `lahore-smog/dagshub` | the three `MLFLOW_TRACKING_*` values, read by the ECS task at start | `docs/aws_deployment.md` |
| K8s Secret `mlflow-credentials` | the same values for the API pods on Minikube | `docs/kubernetes.md` |
| K8s Secret `dagshub-credentials` (namespace `kubeflow`) | DagsHub login for the pipeline pods (DVC and MLflow) | `docs/kubeflow_setup.md` |
| `.dvc/config.local` | DagsHub token and S3 key for DVC | `docs/s3_storage.md` |
| GitHub Secrets `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, `AWS_REGION` | CI login to AWS | Module 9.1 |

The ECS task role can read only `lahore-smog/dagshub-*` (`aws/ecs-execution-secrets-policy.json`).

## Rules

- Read secrets from environment variables only. Never hard-code or log them.
- Do not paste a key into a file that is committed, a screenshot or a chat.
- If a key is shown by mistake: delete it in IAM (or revoke the DagsHub token), create a new one, and update the three places above.
- Docker images do not contain `.env` (`.dockerignore`).

## How this is checked

`tests/test_secrets.py` runs in CI and fails if:

- `.env` or `.dvc/config.local` is tracked, or `.env` is no longer in `.gitignore`;
- `.env.example` has a name that is missing or a value that is not empty;
- a tracked file contains an AWS access key id, a private key, or a 40-character token next to the word token, password, secret or api_key.

Trivy (Module 11.1) also scans for secrets in the image and the repository.
