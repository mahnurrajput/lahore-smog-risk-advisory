# Regenerates docs/architecture_diagram.png (needs matplotlib).
#   python docs/diagrams/architecture_diagram.py docs/architecture_diagram.png
"""Architecture diagram of the Lahore Smog Risk Advisory System."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

import sys
OUT = sys.argv[1] if len(sys.argv)>1 else 'out.png'
W, H = 200, 129
fig, ax = plt.subplots(figsize=(20, 12.9), dpi=150)
ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")

INK, MUTED = "#1f2933", "#52606d"
C = {  # layer -> (band fill, box fill, edge)
    "data":  ("#eaf3fb", "#ffffff", "#3b82c4"),
    "feat":  ("#eef7ee", "#ffffff", "#4a9d5b"),
    "train": ("#fbf3e4", "#ffffff", "#d08a1c"),
    "serve": ("#f3eefb", "#ffffff", "#7b5cc4"),
    "mon":   ("#fbecec", "#ffffff", "#c45050"),
    "loop":  ("#f1f3f5", "#ffffff", "#6b7785"),
    "ci":    ("#e9f6f6", "#ffffff", "#2a9d9d"),
    "ext":   ("#ffffff", "#f7f7f7", "#9aa5b1"),
}

def band(x, y, w, h, title, key, left=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.2,rounding_size=1.6",
                 fc=C[key][0], ec=C[key][2], lw=1.4, zorder=0))
    ax.text((x + 2) if left else (x + w / 2), y + h - 1.7, title, ha=("left" if left else "center"), va="top", fontsize=11.5,
            fontweight="bold", color=C[key][2], zorder=3)

def box(x, y, w, h, text, key, size=8.6, bold_first=True):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.15,rounding_size=0.9",
                 fc=C[key][1], ec=C[key][2], lw=1.2, zorder=2))
    lines = text.split("\n")
    n = len(lines)
    for i, line in enumerate(lines):
        yy = y + h / 2 + (n / 2 - i - 0.5) * 2.05
        ax.text(x + w / 2, yy, line, ha="center", va="center", fontsize=size,
                color=INK if (i == 0 and bold_first) else MUTED,
                fontweight="bold" if (i == 0 and bold_first) else "normal", zorder=3)
    return (x, y, w, h)

def arrow(p, q, color=MUTED, style="-|>", lw=1.3, rad=0.0, ls="-"):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=11, lw=lw, color=color,
                 connectionstyle=f"arc3,rad={rad}", linestyle=ls, zorder=4, shrinkA=1, shrinkB=1))

def label(x, y, text, size=7.6, color=MUTED, ha="center", style="italic"):
    ax.text(x, y, text, ha=ha, va="center", fontsize=size, color=color, style=style, zorder=5,
            bbox=dict(fc="white", ec="none", pad=0.6, alpha=0.9))

# ---- title -------------------------------------------------------------------------------
ax.text(2, H - 1.5, "Lahore Smog Risk Index & Safe-Activity Advisory System", fontsize=18,
        fontweight="bold", color=INK, va="top")
ax.text(2, H - 5.2, "Architecture: data, features, training, serving, monitoring and the retraining loop "
        "(hourly = Airflow ingestion_dag, daily = Airflow retraining_dag)", fontsize=10.5, color=MUTED, va="top")

# ---- column bands ------------------------------------------------------------------------
TOP, BOT = 119.5, 40
HB = TOP - BOT
band(1,   BOT, 36, HB, "1  Data ingestion", "data")
band(40,  BOT, 36, HB, "2  Features (Feast)", "feat")
band(79,  BOT, 40, HB, "3  Training (Kubeflow)", "train")
band(122, BOT, 40, HB, "4  Serving", "serve")
band(165, BOT, 34, HB, "5  Monitoring", "mon")

# ---- 1 data ------------------------------------------------------------------------------
oa  = box(3, 104, 15, 8, "OpenAQ API v3\n18 stations", "ext", 8)
om  = box(20, 104, 15, 8, "Open-Meteo\nLahore weather", "ext", 8)
ing = box(3, 92, 32, 8, "Airflow ingestion_dag (hourly)\nfetch_openaq, fetch_weather", "data")
mrg = box(3, 81, 32, 8, "merge_data\nstation rows + weather by UTC hour", "data")
val = box(3, 70, 32, 8, "validate (pandera)\nranges, freshness: skip stale station", "data")
raw = box(3, 57, 32, 9, "data/raw  (DVC tracked)\nremotes: DagsHub and S3", "data")
box(3, 45, 32, 8, "Stations: 18 allowlisted\nconfigs/pipeline_config.yaml", "data", 8)
arrow((10.5, 104), (10.5, 100)); arrow((27.5, 104), (27.5, 100))
arrow((19, 92), (19, 89)); arrow((19, 81), (19, 78)); arrow((19, 70), (19, 66))

# ---- 2 features --------------------------------------------------------------------------
pre = box(42, 102, 32, 9, "preprocessing + risk_labeling\n23 features, 3 labels\n(5-hour averages, past-only features)", "feat", 8.2)
off = box(42, 89, 32, 9, "Offline store\ndata/processed/features.parquet", "feat")
mat = box(42, 77, 32, 8, "materialize\nloads the newest row per station", "feat")
onl = box(42, 64, 32, 9, "Online store (SQLite)\nlatest features, 1 row per station", "feat")
box(42, 52, 32, 8, "Feature definitions\nentity: station_id, 1 feature view", "feat", 8)
arrow((35, 74), (42, 105), rad=-0.1)
arrow((58, 102), (58, 98)); arrow((58, 89), (58, 85)); arrow((58, 77), (58, 73))

# ---- 3 training --------------------------------------------------------------------------
kfp = box(81, 105, 36, 7, "Kubeflow Pipelines (Minikube)\npreprocess -> train -> evaluate", "train", 8.4)
trn = box(81, 92, 36, 9, "train\nLogistic Regression baseline + XGBoost\n(tune.py grid), MultiOutputClassifier", "train", 8.2)
evl = box(81, 79, 36, 9, "evaluate + quality gate\navg macro-F1 >= 0.35 and >= champion\nfail = not registered", "train", 8.2)
mlf = box(81, 60, 36, 14, "MLflow on DagsHub\nexperiments: lahore-smog-risk, monitoring\nModel Registry: lahore-smog-risk\nalias @champion", "train", 8.2)
box(81, 45, 36, 8, "governance\nmodel_comparison.py, rollback.py", "train", 8.2)
arrow((99, 105), (99, 101)); arrow((99, 92), (99, 88)); arrow((99, 79), (99, 74))
arrow((74, 94), (81, 96), rad=-0.1)
arrow((99, 53), (99, 60), style="<|-|>")

# ---- 4 serving ---------------------------------------------------------------------------
api = box(124, 98, 36, 14, "Flask API (gunicorn, Docker)\nGET /health, /model-info, /metrics\nPOST /predict -> 3 windows + advisory\nloads @champion at start-up", "serve", 8.2)
ecs = box(124, 85, 36, 9, "AWS ECS Fargate\nECR image, Secrets Manager, public IP", "serve", 8.2)
k8s = box(124, 74, 36, 8, "Kubernetes (Minikube)\n3 replicas, probes, K8s Secret", "serve", 8.2)
bnt = box(124, 63, 36, 8, "BentoML service\nsame contract as Flask", "serve", 8.2)
bat = box(124, 51.5, 36, 9, "batch_predict (hourly)\nonline features -> @champion", "serve", 8.2)
prd = box(124, 42, 36, 6, "data/predictions/predictions.csv", "serve", 8.2)
arrow((117, 68), (124, 104), color=C["serve"][2], rad=-0.12)
arrow((142, 98), (142, 94)); arrow((142, 51.5), (142, 48))
xs = [74, 77.5, 77.5, 122.3, 122.3]; ys = [65.5, 65.5, 42.3, 42.3, 56]
ax.plot(xs, ys, color=MUTED, lw=1.3, zorder=4, solid_capstyle="butt")
arrow((122.3, 56), (124, 56))
label(99, 42.3, "online features to batch_predict", 7.4)

# ---- 5 monitoring ------------------------------------------------------------------------
prm = box(167, 103, 30, 8, "Prometheus\nrequests, errors, latency", "mon", 8.2)
grf = box(167, 92, 30, 8, "Grafana dashboard + alert\nerror rate > 5% for 5 min", "mon", 8.2)
cwl = box(167, 81, 30, 8, "CloudWatch Logs\n/ecs/lahore-smog-api", "mon", 8.2)
drf = box(167, 69, 30, 9, "drift_check (Evidently)\nlast 7 days vs training data\nreturns True / False", "mon", 8.2)
gtr = box(167, 56, 30, 10, "ground_truth\npredictions vs actual outcome\nperformance.csv + MLflow 'monitoring'", "mon", 8.0)
arrow((160, 105), (167, 107)); arrow((182, 103), (182, 100))
arrow((160, 90), (167, 85), rad=0.1)
arrow((160, 45), (170, 56), rad=-0.2)
ax.text(178, 52.2, "actual outcomes from\nmerged.parquet", fontsize=7.4, color=MUTED, ha="center", va="center", style="italic")

# ---- retraining loop band ----------------------------------------------------------------
band(1, 13, 198, 24, "Daily retraining loop (Airflow retraining_dag)", "loop", left=True)
bw, gap, x = 21, 2.6, 3
tasks = [("ground_truth\nscore last 7 days\n(10.5)"), ("drift_check\nEvidently True/False\n(10.3)"),
         ("decide (ShortCircuit)\ndrift, low F1,\nweekly or manual"), ("version_data\ndvc add / push\nDagsHub + S3"),
         ("trigger_kfp\nsubmits Kubeflow run\ngit commit + DVC hash")]
boxes = []
for t in tasks:
    boxes.append(box(x, 17, bw, 13, t, "loop", 8.0)); x += bw + gap
for a, b in zip(boxes, boxes[1:]):
    arrow((a[0] + a[2], a[1] + a[3] / 2), (b[0], b[1] + b[3] / 2))
last = boxes[-1]
arrow((last[0] + last[2] / 2, 30.2), (last[0] + last[2] / 2, 39.6), color=C["train"][2], lw=1.8)
ax.text(last[0] + last[2] / 2 + 1.5, 35.2, "retrain Kubeflow", fontsize=8.4, color=C["train"][2], fontweight="bold", ha="left", va="center")
# right part of the band: feedback note + legend
box(128, 18.5, 33, 11, "Monitoring feeds the decision\ndecide reads the drift result and\nthe latest macro-F1 (performance.csv)", "mon", 8.0)
arrow((193, 56), (193, 38.2), color=C["mon"][2], lw=1.2, ls="--")
arrow((193, 38.2), (162.5, 29.5), color=C["mon"][2], lw=1.2, ls="--", rad=0.0)
ax.text(166, 25.5, "Solid arrow: data / control flow\nDashed: monitoring feedback\nColours: one per layer", fontsize=7.8,
        color=MUTED, va="center", ha="left", linespacing=1.5)

# ---- CI/CD strip -------------------------------------------------------------------------
band(1, 1, 198, 10.5, "", "ci")
ax.text(3, 6.2, "CI/CD and security\n(GitHub Actions)", fontsize=10.5, fontweight="bold", color=C["ci"][2], va="center", linespacing=1.3)
steps = [("CI\nruff, pytest, Docker build", 31), ("Security (Trivy)\nimage + requirements.txt", 34),
         ("Deploy\nbuild + push to ECR", 28), ("Manual approval, then ECS\nGitHub Environment 'production'", 40)]
xx, prev = 40, None
for txt, w in steps:
    b = box(xx, 2.4, w, 6.4, txt, "ci", 7.8)
    if prev: arrow((prev[0] + prev[2], 5.6), (xx, 5.6))
    prev = b; xx += w + 3.2

plt.savefig(OUT, bbox_inches="tight", facecolor="white")
