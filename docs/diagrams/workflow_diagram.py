# Regenerates docs/workflow_diagram.png (needs matplotlib).
#   python docs/diagrams/workflow_diagram.py docs/workflow_diagram.png
import sys
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

fig, ax = plt.subplots(figsize=(18, 10))
ax.set_xlim(0, 172)
ax.set_ylim(0, 94)
ax.axis("off")
INK, MUTED = "#1f2937", "#4b5563"
CODE, MODEL, RUN = (
    ("#eef6ff", "#2f7fc1"),
    ("#fff4e0", "#d07f00"),
    ("#edf7ee", "#2e8b57"),
)
STOP = ("#fdecec", "#c0392b")


def lane(y, h, title, k, tx=3):
    ax.add_patch(
        FancyBboxPatch(
            (1, y),
            170,
            h,
            boxstyle="round,pad=0,rounding_size=1.5",
            fc=k[0],
            ec="none",
            zorder=0,
        )
    )
    ax.text(
        tx,
        y + h - 2.2,
        title,
        fontsize=12.5,
        fontweight="bold",
        color=k[1],
        va="center",
    )


def box(cx, cy, title, sub, k, w=23, h=11):
    ax.add_patch(
        FancyBboxPatch(
            (cx - w / 2, cy - h / 2),
            w,
            h,
            boxstyle="round,pad=0,rounding_size=1",
            fc="white",
            ec=k[1],
            lw=1.8,
            zorder=3,
        )
    )
    ax.text(
        cx,
        cy + 2.2,
        title,
        ha="center",
        va="center",
        fontsize=10.5,
        fontweight="bold",
        color=INK,
        zorder=4,
    )
    ax.text(
        cx,
        cy - 2.2,
        sub,
        ha="center",
        va="center",
        fontsize=8.4,
        color=MUTED,
        zorder=4,
        linespacing=1.2,
    )


def arrow(p, q, c=MUTED, ls="-"):
    ax.add_patch(
        FancyArrowPatch(
            p,
            q,
            arrowstyle="-|>",
            mutation_scale=15,
            lw=1.7,
            color=c,
            ls=ls,
            shrinkA=0,
            shrinkB=0,
            zorder=5,
        )
    )


def tag(x, y, s, c=MUTED):
    ax.text(
        x,
        y,
        s,
        ha="center",
        va="center",
        fontsize=8.6,
        style="italic",
        color=c,
        zorder=6,
        bbox=dict(fc="white", ec="none", pad=1.5),
    )


ax.text(
    1,
    91,
    "Workflow: from a code push to deployment, monitoring and retraining",
    fontsize=18,
    fontweight="bold",
    color=INK,
)
lane(64, 23, "A. Code change (GitHub Actions)", CODE)
lane(20, 41, "B. Model update (Airflow + Kubeflow + MLflow)", MODEL)
lane(1, 16, "C. Running system and monitoring", RUN, tx=19)

X = [15, 43, 71, 99, 127, 155]
box(X[0], 73, "Push / pull request", "feature branch", CODE)
box(X[1], 73, "CI + security", "ruff, pytest, Docker build\nTrivy scan", CODE)
box(X[2], 73, "Review and merge", "pull request, green CI\nmerge to main", CODE)
box(X[3], 73, "Deploy workflow", "build image\npush to ECR", CODE)
box(X[4], 73, "production env", "deploy job\n(no reviewer yet)", CODE)
box(X[5], 73, "ECS rollout", "Fargate service\nnew task", CODE)
for a, b in zip(X, X[1:]):
    arrow((a + 11.5, 73), (b - 11.5, 73))

box(X[0], 44, "decide (daily)", "drift, low macro-F1,\nweekly or manual", MODEL)
box(X[1], 44, "validate + version", "validate_data, then\ndvc push (DagsHub, S3)", MODEL)
box(X[2], 44, "Train (Kubeflow)", "preprocess, train\nbaseline + XGBoost", MODEL)
box(X[3], 44, "Evaluate + gate", "macro-F1 >= 0.35 and\n>= champion", MODEL)
box(X[4], 44, "@champion", "register in MLflow\nmove the alias", MODEL)
box(X[5], 44, "Restart the API", "manual: load the\nnew @champion", MODEL)
for a, b in zip(X, X[1:]):
    arrow((a + 11.5, 44), (b - 11.5, 44))
tag(113, 46.2, "pass", "#2e8b57")
box(X[3], 28, "Gate failed", "nothing registered\nchampion stays", STOP, h=10)
arrow((X[3], 38.5), (X[3], 33), c=STOP[1])
tag(X[3] + 4, 35.8, "fail", STOP[1])
box(
    X[4],
    28,
    "Rollback (manual)",
    "rollback.py moves the\nalias to the old version",
    STOP,
    h=10,
)
arrow((X[4], 33), (X[4], 38.5), c=STOP[1])
arrow((X[5], 67.5), (X[5], 49.5))

box(X[5], 8.5, "API serving", "/predict on ECS\nand Kubernetes", RUN, h=10)
box(X[3], 8.5, "Monitor", "Prometheus, Grafana alert\nCloudWatch logs", RUN, w=27, h=10)
box(
    X[1],
    8.5,
    "Drift + ground truth",
    "Evidently, live macro-F1\nperformance.csv",
    RUN,
    w=27,
    h=10,
)
arrow((X[5], 38.5), (X[5], 13.5))
arrow((X[5] - 11.5, 8.5), (X[3] + 13.5, 8.5))
arrow((X[3] - 13.5, 8.5), (X[1] + 13.5, 8.5))
ax.plot([X[1] - 13.5, X[0]], [8.5, 8.5], color=MUTED, lw=1.7, zorder=5)
arrow((X[0], 8.5), (X[0], 38.5))
tag(X[0], 23, "feeds the\nretraining decision")
fig.savefig(sys.argv[1], dpi=130, bbox_inches="tight", facecolor="white")
