# API on AWS ECS Fargate

The Flask API (`docker/Dockerfile.api`) runs as a Fargate task in `ap-southeast-2` (Sydney).
Evidence: `docs/evidence/9.2_ecs_api_responses.txt`.

## Endpoint

```
http://<PUBLIC_IP>:5000
```

- `<PUBLIC_IP>` is hidden because this repository is public. Read it from
  **ECS > Clusters > lahore-smog-cluster > Tasks > (running task) > Configuration > Networking > Public IP**.
- The IP **changes every time the task restarts**. There is no load balancer or fixed address.
- There is no HTTPS: the demo endpoint uses plain HTTP.

```
curl.exe http://<PUBLIC_IP>:5000/health
curl.exe http://<PUBLIC_IP>:5000/model-info
curl.exe -X POST http://<PUBLIC_IP>:5000/predict -H "Content-Type: application/json" -d "@request.json"
```

## What runs

| Resource | Name | Notes |
|---|---|---|
| ECS cluster | `lahore-smog-cluster` | Fargate only |
| Task definition | `lahore-smog-api` | `aws/ecs-task-definition.json`: 0.25 vCPU, 1 GiB, `APP_ENV=prod` |
| Service | `lahore-smog-api` | `aws/ecs-service.json`: 1 task, public IP |
| Image | ECR `lahore-smog-api:latest` | Built and pushed by `.github/workflows/deploy.yml` |
| Logs | CloudWatch `/ecs/lahore-smog-api` | Kept for 7 days |
| Secret | Secrets Manager `lahore-smog/dagshub` | The three `MLFLOW_TRACKING_*` values |

`ACCOUNT_ID`, `SUBNET_ID` and `SECURITY_GROUP_ID` in the JSON files are placeholders. The real values are not stored in the repository.

At start-up the container loads `models:/lahore-smog-risk@champion` from DagsHub MLflow, then serves requests. It does not load a model per request.

## Access controls

| Control | Setting |
|---|---|
| Network | Security group `lahore-smog-api-sg` allows **only TCP 5000** from anywhere. No SSH, no other ports |
| Secrets | The DagsHub login is in Secrets Manager and is read by the task at start. It is not in the image, the task definition or Git |
| Task role | `ecsTaskExecutionRole` pulls the image, writes logs, and can read **only** `lahore-smog/dagshub-*` |
| CI/CD user | `smog-deployer` (`aws/iam-policy.json`): push to one ECR repository, update ECS services, read one log group, read and write one S3 bucket (`docs/s3_storage.md`). No console login |
| Inputs | The API checks every field and returns `400` for invalid requests. It does not log request values |
| Authentication | **None.** Anyone who knows the IP can call the API. It only returns predictions and cannot change anything |

## Start and stop (cost control)

A running Fargate task costs money. Stop it when you are not testing.

- **Stop:** ECS > `lahore-smog-cluster` > `lahore-smog-api` > **Update** > desired tasks `0`.
- **Start:** the same page, desired tasks `1`. Wait 2 to 3 minutes, then read the new public IP.

## If the task does not start

Open the task and read **Stopped reason**, or the CloudWatch log group `/ecs/lahore-smog-api`.
Typical causes: the secret cannot be read, no `@champion` model exists, or the image cannot be pulled.

## Clean up

Delete the service, cluster, task definitions, security group, secret, log group, ECR repository,
IAM user `smog-deployer` and its access key when the project ends (see the teardown steps in Module 11.2).
