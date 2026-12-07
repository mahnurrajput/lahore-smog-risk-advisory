"""Compare a candidate run with the current @champion (Module 11.4).

Both models are scored on the SAME deterministic time-based test split, using
the functions in src/models/evaluate.py, so the numbers are comparable. The
decision uses evaluate.passes_quality_gate(), the one place the promotion rule
lives. This script only reports: it never registers a model or moves an alias.

Usage:
    python -m governance.model_comparison <candidate_run_id>
    python -m governance.model_comparison <candidate_run_id> --champion-run-id <run_id>
"""

import argparse
import logging

from mlflow import MlflowClient
from mlflow.exceptions import MlflowException

from src.data.ingest_weather import load_config
from src.models.evaluate import current_champion_score, passes_quality_gate, recompute_candidate
from src.models.train import load_mlflow_env, load_model_params

log = logging.getLogger(__name__)


def compare(candidate, champion, label_cols, min_avg_macro_f1):
    """Compare two metric dicts (keys from compute_metrics).

    champion is None when there is no champion yet. Returns a dict with one row
    per window, the average, and the gate decision.
    """
    rows = []
    for label in label_cols:
        row = {"window": label}
        for metric in ("macro_f1", "accuracy"):
            key = f"{metric}_{label}"
            row[f"candidate_{metric}"] = candidate[key]
            row[f"champion_{metric}"] = champion[key] if champion else None
        rows.append(row)

    champion_avg = champion["avg_macro_f1"] if champion else None
    return {
        "rows": rows,
        "candidate_avg_macro_f1": candidate["avg_macro_f1"],
        "champion_avg_macro_f1": champion_avg,
        "min_avg_macro_f1": min_avg_macro_f1,
        "would_pass_gate": passes_quality_gate(candidate["avg_macro_f1"], champion_avg, min_avg_macro_f1),
    }


def _fmt(value):
    return "-" if value is None else f"{value:.4f}"


def format_report(result):
    """The comparison as plain text."""
    lines = [f"{'window':<14}{'cand F1':>10}{'champ F1':>10}{'cand acc':>10}{'champ acc':>10}"]
    for r in result["rows"]:
        lines.append(
            f"{r['window']:<14}{_fmt(r['candidate_macro_f1']):>10}{_fmt(r['champion_macro_f1']):>10}"
            f"{_fmt(r['candidate_accuracy']):>10}{_fmt(r['champion_accuracy']):>10}"
        )
    cand, champ = result["candidate_avg_macro_f1"], result["champion_avg_macro_f1"]
    lines.append(f"{'average F1':<14}{_fmt(cand):>10}{_fmt(champ):>10}")
    lines.append("")
    lines.append(f"Minimum average macro-F1 (quality gate): {result['min_avg_macro_f1']}")
    if champ is None:
        lines.append("There is no champion yet, so only the minimum applies.")
    else:
        lines.append(f"Candidate minus champion: {cand - champ:+.4f}")
    verdict = "WOULD PASS the gate -> promotion allowed" if result["would_pass_gate"] else "WOULD FAIL the gate -> champion stays"
    lines.append(f"Verdict: {verdict}")
    return "\n".join(lines)


def champion_run_id(name, alias):
    """Run id behind the current @champion, or None."""
    try:
        return MlflowClient().get_model_version_by_alias(name, alias).run_id
    except MlflowException:
        return None


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate_run_id")
    parser.add_argument("--champion-run-id", help="compare with this run instead of the current @champion")
    args = parser.parse_args()

    load_mlflow_env()
    cfg = load_config()
    params = load_model_params()
    name, alias = cfg["mlflow"]["registered_model_name"], cfg["mlflow"]["champion_alias"]
    label_cols = [w["label"] for w in cfg["labels"]["windows"]]

    candidate, _ = recompute_candidate(args.candidate_run_id, cfg, params)

    champ_id = args.champion_run_id or champion_run_id(name, alias)
    champion = recompute_candidate(champ_id, cfg, params)[0] if champ_id else None
    if champ_id:
        log.info("Champion run: %s (score logged at promotion: %s)", champ_id, current_champion_score(name, alias))

    result = compare(candidate, champion, label_cols, params["quality_gate"]["min_avg_macro_f1"])
    print(format_report(result))


if __name__ == "__main__":
    main()
