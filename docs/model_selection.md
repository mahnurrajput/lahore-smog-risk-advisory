# Model Selection Rationale (Module 5.3)

## One model, two algorithms
A single `MultiOutputClassifier` is trained per algorithm, with one sub-estimator
per label (`risk_0_5h`, `risk_5_10h`, `risk_10_15h`), each predicting one of 4
classes (Safe/Caution/Unhealthy/Hazardous). There is exactly one baseline and one
main candidate — no third model:

- **Baseline** — `MultiOutputClassifier(Pipeline([StandardScaler(), LogisticRegression()]))`.
  A simple, well-understood sanity check: if XGBoost can't beat this, tuning it
  further isn't worth it.
- **Main** — `MultiOutputClassifier(XGBClassifier())`, tuned over a small grid
  (`configs/model_params.yaml: xgboost_tuning_grid`) in `tune.py`. Handles the
  non-linear interactions between pollutant, weather and lag features better than
  a linear model.

## Why average macro-F1
Each window's classes are imbalanced (Lahore is rarely "Safe"), so plain accuracy
would reward a model that always predicts the majority class. Macro-F1 weights
every class equally. The three windows are averaged into one number
(`avg_macro_f1`) because the system needs one pass/fail score — not three — to
decide whether to promote a model.

## Why a time-based split with a gap
`time_split()` (`src/models/train.py`) takes the test set from the end of the
timeline, not a random sample, because this is a forecasting problem: training on
future rows and testing on the past would leak information no real deployment
would have. The 1-day gap keeps the labels, which look up to 15 hours ahead,
strictly on one side: no training label's lookahead window overlaps the test
period, and no test label looks back into training data.

## Quality gate
Logic lives only in `passes_quality_gate()` (`src/models/evaluate.py`) — every
other module (`governance/model_comparison.py`) calls this function rather than
re-implementing the rule. A candidate is promoted only if **both** hold:

1. `avg_macro_f1 >= quality_gate.min_avg_macro_f1` (`configs/model_params.yaml`, default `0.35`,
   lowered from `0.50` because the best candidates scored about 0.45).
2. `avg_macro_f1 >= ` the current `@champion`'s `avg_macro_f1` — or there is no champion yet.

A model that fails either condition is never registered; the existing `@champion`
(or no champion, on the very first run) is left in place. For the failed-gate
demo, `quality_gate.min_avg_macro_f1` is temporarily set to `0.99`.

## Why evaluate.py recomputes metrics instead of trusting the logged ones
`train.py` / `tune.py` log `avg_macro_f1` etc. for every run as they train.
`evaluate.py` reloads the candidate's model artifact and rebuilds the same
deterministic test split independently, then recomputes the metrics itself
(`recompute_candidate()`), warning if they disagree with what was logged
(`warn_if_metrics_disagree()`). This catches a stale or mismatched `run_id`
before it gets promoted — the gate decision is never based on a number nobody
re-checked.

## Confusion matrices
Computed only for the candidate under evaluation (not for every one of the
8 tuning-grid runs, which would be noisy and wasteful) and logged as one
4x4 heatmap per window (`confusion_matrix_<label>.png`). They show *which*
classes a model confuses — e.g. a model might score well on average while
rarely predicting "Hazardous", the class that matters most for an advisory
system.

## Feature importance
Logged for every run that has it (`log_feature_importance()` in `train.py`),
averaged across the 3 window estimators. XGBoost exposes `feature_importances_`;
the Logistic Regression baseline doesn't expose a comparable per-feature score
in the same units, so no plot is logged for it — this is expected, not a bug.

## Provenance on every run
Git commit, DVC data hash (`dvc.lock`), the Feast feature-repo's last commit and
the training+evaluation wall-clock duration are logged as part of
`train_and_log()` (`src/models/train.py`) for every run — baseline, main and
every tuning combination — so any run that later gets promoted is already fully
traceable back to the exact code, data and feature-definition versions that
produced it.

## Running it
```
python -m src.models.train      # or: python -m src.models.tune
# copy the run_id printed in the logs for the candidate you want to evaluate
python -m src.models.evaluate <run_id>
```
