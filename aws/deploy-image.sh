#!/usr/bin/env bash
# Deploy one image tag of lahore-smog-api to the ECS service (used by .github/workflows/deploy.yml).
#
#   aws/deploy-image.sh <image tag>
#
# <image tag> is a commit hash from the Deploy workflow, or "latest". Giving an older tag is a rollback.
# Needs the AWS CLI with credentials and AWS_REGION set (configure-aws-credentials does this in CI).
set -euo pipefail

TAG="${1:?usage: aws/deploy-image.sh <image tag>}"
CLUSTER="lahore-smog-cluster"
SERVICE="lahore-smog-api"
REPOSITORY="lahore-smog-api"

if ! [[ "$TAG" =~ ^[A-Za-z0-9_.-]{1,128}$ ]]; then
  echo "Invalid image tag: $TAG" >&2
  exit 1
fi

ACCOUNT_ID="$(aws sts get-caller-identity --query Account --output text)"

echo "Checking that $REPOSITORY:$TAG exists in ECR"
aws ecr describe-images --repository-name "$REPOSITORY" --image-ids "imageTag=$TAG" > /dev/null

# Fill the placeholders of the task definition file and set the image tag
python3 - "$ACCOUNT_ID" "$AWS_REGION" "$TAG" "$REPOSITORY" <<'PY'
import json
import sys

account_id, region, tag, repository = sys.argv[1:5]
with open("aws/ecs-task-definition.json") as f:
    text = f.read().replace("ACCOUNT_ID", account_id)
definition = json.loads(text)
definition["containerDefinitions"][0]["image"] = f"{account_id}.dkr.ecr.{region}.amazonaws.com/{repository}:{tag}"
with open("task-definition.rendered.json", "w") as f:
    json.dump(definition, f)
PY

NEW_REVISION="$(aws ecs register-task-definition --cli-input-json file://task-definition.rendered.json \
  --query taskDefinition.taskDefinitionArn --output text)"
echo "Registered ${NEW_REVISION##*/}"

# --force-new-deployment restarts the tasks even when the revision is the same, so the new
# tasks load the current @champion model.
aws ecs update-service --cluster "$CLUSTER" --service "$SERVICE" \
  --task-definition "$NEW_REVISION" --force-new-deployment > /dev/null

echo "Waiting until the service is stable"
aws ecs wait services-stable --cluster "$CLUSTER" --services "$SERVICE"
echo "Deployed $REPOSITORY:$TAG"
