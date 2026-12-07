# Regenerates docs/architecture_diagram.png (needs matplotlib).
#   python docs/diagrams/architecture_diagram.py docs/architecture_diagram.png
import sys
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

W, H = 200, 124
fig, ax = plt.subplots(figsize=(20, 12.4))
ax.set_xlim(0, W)
ax.set_ylim(0, H)
ax.axis("off")
INK, MUTED = "#1f2937", "#4b5563"
Z = {  # fill, edge
    "src": ("#f3f4f6", "#6b7280"),
    "loc": ("#eef6ff", "#2f7fc1"),
    "dh": ("#f1ecfb", "#7c5cc4"),
    "gh": ("#eceff3", "#374151"),
    "aws": ("#fff4e0", "#e08a00"),
    "usr": ("#e9f7ef", "#2e9d5b"),
}


def zone(x, y, w, h, title, k):
    ax.add_patch(
        FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0,rounding_size=1.6",
            fc=Z[k][0],
            ec=Z[k][1],
            lw=2.2,
            zorder=1,
        )
    )
    ax.text(
        x + 1.8,
        y + h - 2.2,
        title,
        ha="left",
        va="center",
        fontsize=12.5,
        fontweight="bold",
        color=Z[k][1],
        zorder=5,
    )


def box(x, y, w, h, t, s, k):
    ax.add_patch(
        FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0,rounding_size=0.9",
            fc="white",
            ec=Z[k][1],
            lw=1.6,
            zorder=3,
        )
    )
    ax.text(
        x + w / 2,
        y + h * 0.66,
        t,
        ha="center",
        va="center",
        fontsize=9.6,
        fontweight="bold",
        color=INK,
        zorder=5,
    )
    if s:
        ax.text(
            x + w / 2,
            y + h * 0.30,
            s,
            ha="center",
            va="center",
            fontsize=8,
            color=MUTED,
            zorder=5,
            linespacing=1.15,
        )


def arrow(p, q, c=MUTED, ls="-", rad=0.0, lw=1.6):
    ax.add_patch(
        FancyArrowPatch(
            p,
            q,
            arrowstyle="-|>",
            mutation_scale=13,
            lw=lw,
            color=c,
            ls=ls,
            connectionstyle=f"arc3,rad={rad}",
            zorder=6,
            shrinkA=0,
            shrinkB=0,
        )
    )


def poly(pts, c=MUTED, ls="-", lw=1.6):
    ax.plot([a for a, b in pts], [b for a, b in pts], color=c, ls=ls, lw=lw, zorder=6)
    arrow(pts[-2], pts[-1], c=c, lw=lw)


def tag(x, y, s, c=MUTED):
    ax.text(
        x,
        y,
        s,
        ha="center",
        va="center",
        fontsize=8,
        style="italic",
        color=c,
        zorder=9,
        bbox=dict(fc="white", ec="none", pad=1.2),
    )


def num(x, y, n, c="#111827"):
    ax.add_patch(plt.Circle((x, y), 1.45, fc=c, ec="white", lw=1.2, zorder=8))
    ax.text(
        x,
        y,
        str(n),
        ha="center",
        va="center",
        fontsize=9,
        fontweight="bold",
        color="white",
        zorder=9,
    )


ax.text(
    2,
    121,
    "Lahore Smog Risk Advisory: system architecture and deployment",
    fontsize=21,
    fontweight="bold",
    color=INK,
    va="center",
)
ax.text(
    2,
    117.6,
    "Where each part runs (local machine, DagsHub, GitHub, AWS) and how data, models and code move between them. Numbers follow the flow list at the bottom.",
    fontsize=10.5,
    color=MUTED,
    va="center",
)

# zones
zone(2, 80, 30, 33, "External data", "src")
zone(36, 24, 84, 89, "Team machine: Docker Compose + Minikube", "loc")
zone(124, 80, 34, 33, "DagsHub (hosted)", "dh")
zone(162, 80, 36, 33, "GitHub", "gh")
zone(124, 24, 74, 52, "AWS  ap-southeast-2", "aws")
zone(2, 24, 30, 52, "Users", "usr")

# external
box(4.5, 97, 25, 9, "OpenAQ API v3", "18 Lahore stations", "src")
box(4.5, 84, 25, 9, "Open-Meteo API", "Lahore weather (CC BY 4.0)", "src")

# local: ingestion + features (Airflow)
box(
    39,
    97,
    38,
    10,
    "Airflow ingestion_dag (hourly)",
    "fetch, merge, validate (pandera)",
    "loc",
)
box(39, 82, 38, 10, "Feast feature store", "offline parquet + online SQLite", "loc")
box(
    80,
    97,
    36,
    10,
    "Airflow retraining_dag (daily)",
    "ground_truth, drift, decide",
    "loc",
)
box(
    80,
    82,
    36,
    10,
    "Kubeflow Pipelines (Minikube)",
    "preprocess, train, evaluate + gate",
    "loc",
)
box(39, 66, 38, 10, "batch_predict (hourly)", "online features + @champion", "loc")
box(80, 66, 36, 10, "DVC data versions", "data/raw, dvc.lock", "loc")
box(
    39,
    49,
    38,
    12,
    "Flask API (gunicorn, Docker)",
    "/health /model-info /metrics /predict",
    "loc",
)
box(80, 49, 36, 12, "Kubernetes on Minikube", "same image, 3 replicas, probes", "loc")
box(39, 28, 24, 15, "Prometheus", "scrapes /metrics\nevery 15 s", "loc")
box(66, 28, 24, 15, "Grafana", "dashboard +\nalert: errors > 5%", "loc")
box(
    93,
    28,
    23,
    15,
    "Drift + ground_truth",
    "drift, live accuracy\nperformance.csv",
    "loc",
)

# dagshub
box(127, 96, 28, 11, "MLflow tracking", "experiments, metrics", "dh")
box(127, 83, 28, 11, "Model Registry", "alias @champion", "dh")
# github
box(165, 96, 30, 11, "Git repository", "code, configs, .dvc files", "gh")
box(165, 83, 30, 11, "GitHub Actions", "CI, Trivy, Deploy", "gh")

# aws
box(127, 58, 28, 12, "ECR", "Docker image registry", "aws")
box(160, 58, 35, 12, "ECS Fargate service", "Flask API, 0.25 vCPU, public IP", "aws")
box(127, 40, 28, 12, "Secrets Manager", "DagsHub token", "aws")
box(160, 40, 35, 12, "CloudWatch Logs", "/ecs/lahore-smog-api", "aws")
box(127, 27, 68, 9, "S3 bucket", "second DVC remote for the raw data", "aws")

# users
box(4.5, 55, 25, 12, "Client", "curl, app or browser", "usr")
box(4.5, 38, 25, 12, "Person at risk", "reads the advisory text", "usr")
ax.text(
    17,
    30.5,
    "Not medical advice",
    ha="center",
    fontsize=8.5,
    style="italic",
    color=MUTED,
)

# flows
arrow((29.5, 101), (39, 102))
num(34, 105, 1)  # OpenAQ -> ingestion
arrow((29.5, 88), (39, 98.5))  # weather -> ingestion
arrow((58, 97), (58, 92))
num(60.2, 94.5, 2)  # ingestion -> feast
arrow((58, 82), (58, 76))  # feast -> batch
poly(
    [(127, 85.5), (122, 85.5), (122, 79), (78.5, 79), (78.5, 71), (77, 71)], c="#7c5cc4"
)
num(100, 79, 3, "#7c5cc4")
tag(112, 80.6, "load @champion", "#7c5cc4")
arrow((116, 90), (127, 98), c="#7c5cc4")
tag(121.5, 94.3, "log", "#7c5cc4")  # KFP -> mlflow (log)
arrow((98, 97), (98, 92))
num(100.2, 94.5, 4)  # retraining -> KFP
arrow((116, 102), (127, 102), c="#7c5cc4")  # retraining reads
arrow((98, 76), (98, 82), c=MUTED)  # dvc -> kfp
arrow((58, 49), (58, 43))
arrow((51, 49), (51, 43))  # flask <-> prom
arrow((63, 35.5), (66, 35.5))  # prom -> grafana
arrow((155, 64), (160, 64))
num(157.5, 67, 6)  # ECR -> ECS
arrow((155, 49), (164, 58), c="#e08a00")
arrow((177, 58), (177, 52))
num(179.5, 55, 8)  # ECS -> logs
arrow((178, 83), (153, 70), c="#374151", rad=0.05)
num(167, 78, 5, "#374151")  # Actions -> ECR
arrow((180, 94.5), (180, 96), c="#374151")
poly(
    [(29.5, 61), (34, 61), (34, 22), (199, 22), (199, 64), (195, 64)],
    c="#2e9d5b",
    ls="--",
)
num(90, 22, 7, "#2e9d5b")
tag(110, 22, "POST /predict to the ECS IP", "#2e9d5b")
arrow((17, 55), (17, 50), c="#2e9d5b")
arrow((116, 66), (127, 34), c="#e08a00", ls="--")
tag(118.8, 52, "dvc push", "#e08a00")  # dvc -> s3

# flow legend
ax.text(2, 18.5, "Flows", fontsize=12, fontweight="bold", color=INK, va="center")
flows = [
    "1  Hourly: Airflow pulls OpenAQ and Open-Meteo, merges by UTC hour, validates; stale stations are skipped.",
    "2  Features: built (23 past-only features, 3 labels), written to Feast offline store, newest row per station to the online store.",
    "3  Models: Kubeflow trains Logistic Regression and XGBoost, logs to MLflow (DagsHub); only a model passing the gate gets @champion.",
    "4  Daily: retraining_dag scores past predictions, runs the drift check and decides; if needed it versions data and starts Kubeflow.",
    "5  Delivery: a push runs CI and Trivy; Deploy builds the image and pushes it to ECR; it then deploys through the production environment.",
    "6  ECS pulls the image from ECR; the DagsHub token comes from Secrets Manager. 7  Clients call POST /predict on the ECS public IP.",
    "8  The container logs go to CloudWatch; locally Prometheus and Grafana watch the same API contract. Raw data is mirrored to DagsHub and S3 (DVC).",
]
for i, f in enumerate(flows):
    ax.text(2, 15.6 - i * 2.2, f, fontsize=9.2, color=INK, va="center")
fig.savefig(sys.argv[1], dpi=120, bbox_inches="tight", facecolor="white")
