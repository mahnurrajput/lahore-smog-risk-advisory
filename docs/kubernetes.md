# Kubernetes on Minikube (Module 9.3)

The Flask API runs on a local Minikube cluster, using the same image as Docker Compose and ECS.
Files: `k8s/api-deployment.yaml`, `k8s/api-service.yaml`.

## Run it

Run these in a terminal where `docker` and `minikube` work (WSL2 or Docker Desktop on Windows).

```bash
# 1. Start the cluster and build the image
minikube start --driver=docker
docker build -f docker/Dockerfile.api -t lahore-smog-api:0.1 .

# 2. Copy the image into Minikube (the Deployment uses imagePullPolicy: Never)
minikube image load lahore-smog-api:0.1
#    On Windows this can fail with "replace a Win drive letter to a volume name".
#    Workaround: docker save -o smog-api.tar lahore-smog-api:0.1 && minikube image load smog-api.tar

# 3. Put the DagsHub credentials in a K8s Secret (values come from your .env, never from Git).
#    Only the three MLFLOW_* values go in, not the AWS or OpenAQ keys.
set -a; source .env; set +a
kubectl create secret generic mlflow-credentials \
  --from-literal=MLFLOW_TRACKING_URI="$MLFLOW_TRACKING_URI" \
  --from-literal=MLFLOW_TRACKING_USERNAME="$MLFLOW_TRACKING_USERNAME" \
  --from-literal=MLFLOW_TRACKING_PASSWORD="$MLFLOW_TRACKING_PASSWORD"

# 4. Deploy
kubectl apply -f k8s/
kubectl rollout status deployment/smog-api
```

## Check it

```bash
URL=$(minikube service smog-api --url)     # keep this terminal open on the docker driver
curl $URL/health
curl $URL/model-info
```

`/predict` is used as in the README curl examples.

## Probes

- **Readiness** (`GET /health`): a pod receives traffic only after this passes. gunicorn starts
  listening only after the `@champion` model has loaded from DagsHub, so a ready pod can predict.
- **Liveness** (`GET /health`): if it fails 3 times in a row, Kubernetes restarts the container.
  Its first check is after 90 s so a slow model download is not mistaken for a hang.

## Scale to 3 replicas and replace a pod (evidence)

```bash
kubectl scale deployment/smog-api --replicas=3
kubectl get pods -l app=smog-api -w          # wait until all 3 are Running and READY 1/1

kubectl delete pod <one-pod-name>
kubectl get pods -l app=smog-api             # a new pod appears at once; the count returns to 3
```

Save the output as `docs/evidence/9.3_k8s_scale_and_replace.txt` (and a screenshot as
`9.3_k8s_pods.png`). While the pod is deleted, `curl $URL/health` keeps working because the
other two pods are still serving.

To roll out a newly promoted champion: `kubectl rollout restart deployment/smog-api`
(the API loads `@champion` only at start-up).

## How load balancing works, and its limits

- The Service has one virtual IP. `kube-proxy` forwards each new **connection** to one of the
  pods that pass the readiness probe, roughly at random. A pod that is not ready, or that was
  deleted, gets no new traffic.
- It balances connections, not requests: a client that keeps one connection open (HTTP
  keep-alive) stays on the same pod. Curl runs open a new connection each time, so they spread out.
- It does not look at load: a busy pod and an idle pod get about the same share.
- Minikube runs on one machine, so more replicas do **not** add capacity beyond that laptop's CPU
  and RAM; it shows the mechanism, not real scaling. Each replica also loads its own copy of the
  model, so scaling up costs memory and start-up time.
- `NodePort` is for local testing only. In a real cluster a cloud load balancer or ingress would
  sit in front, but the plan does not use load balancers.
- Replicas are stateless, which is why this works: the model is read-only and the API does not
  write files or call Feast.

## Clean up

```bash
kubectl delete -f k8s/
kubectl delete secret mlflow-credentials
minikube stop        # or: minikube delete
```
