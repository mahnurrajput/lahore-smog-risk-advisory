# Model governance: approval gates, rollback and the failed-gate demo (Module 11.4)

Who may change what, and how to undo it. The rules come from the project plan (Sections 6 and 12).

## 1. Approval gates

| Step | Gate | Automatic or manual |
|---|---|---|
| Code change reaches `main` | Pull request with CI green (lint, tests, build, Trivy). Not enforced: `main` has no branch protection yet | Manual |
| Train and evaluate a model | `evaluate.py` recomputes the metrics on the time-based test split | Automatic |
| Promote a model to `@champion` | **Quality gate**: average macro-F1 >= `quality_gate.min_avg_macro_f1` (`configs/model_params.yaml`) **and** at least as good as the current champion. Only a model that passes is registered | Automatic, only if the gate passes |
| Deploy an image to ECS | CI green on `main`, deployed through the GitHub Environment `production`. No required reviewer is configured yet (a repository admin can add one) | Automatic |
| Roll out a new champion to the running API | Run the Deploy workflow by hand (`workflow_dispatch`) or `kubectl rollout restart` | Manual |
| Roll back the champion | `governance/rollback.py`, then restart the API | Manual |

A model that fails the gate is **never registered**, so the registry only holds models that were good enough to be champion.
The API loads `@champion` once at start-up, so moving the alias changes nothing until the API is restarted.

## 2. Compare a candidate with the champion

```bash
python -m governance.model_comparison <candidate_run_id>
```

Both models are scored on the same test split with `src/models/evaluate.py`, and the verdict uses `passes_quality_gate()`, the one place the rule lives.
The script only reports. It never registers a model or moves the alias. Output: per-window macro-F1 and accuracy for both models, the difference, and `WOULD PASS` or `WOULD FAIL`.

## 3. Rollback

```bash
python -m governance.rollback --dry-run        # show the change, make none
python -m governance.rollback                  # @champion -> the previous version
python -m governance.rollback --to-version 2   # @champion -> a chosen version
```

1. Run with `--dry-run` first and check the two version numbers.
2. Run it for real. The version it moves back to gets the tag `rolled_back_from=<old champion version>`.
3. Restart the API so it loads the old model:
   - ECS: Actions > **Deploy** > Run workflow, `image_tag` = `latest`, and approve the `production` environment if a reviewer has been configured.
   - Kubernetes: `kubectl rollout restart deployment/lahore-smog-api`.
4. Check `GET /model-info`: `model_version` must show the old version.
5. Write down why in the pull request or team chat. Find the cause before the next promotion.

It refuses (exit code 1, nothing changed) if there is no older version or the chosen version does not exist.
To go back to an older **code** version instead, give the Deploy workflow an older commit hash as `image_tag` (`docs/aws_deployment.md`).

## 4. Failed-gate demo (gate set to 0.99 once)

Purpose: show that a model below the gate is not promoted.

1. In `configs/model_params.yaml` set `quality_gate.min_avg_macro_f1: 0.99`. **Do not commit this.**
2. Run `python -m src.models.evaluate <candidate_run_id>` with any candidate run that is not the champion's run.
3. Expected log: `Gate FAILED for run ...: avg_macro_f1=0.4..., min=0.9900` and `Quality gate FAILED -> champion unchanged`.
4. Check in the MLflow registry that no new version appeared and `@champion` is unchanged.
5. Put the value back to its normal setting (`git checkout configs/model_params.yaml`).
6. Save the log and a registry screenshot as `docs/evidence/11.4_failed_gate.txt` and `.png`.

`tests/test_governance.py::test_failed_gate_demo_value_blocks_everything` checks the same rule without MLflow.

## 5. Status of the demos

| Item | Status |
|---|---|
| `model_comparison.py` and `rollback.py` | Done and unit-tested (`tests/test_governance.py`) |
| Rollback against the real registry | Dry run done: `docs/evidence/11.4_rollback_dry_run.txt`. The registry has only one version, so a real rollback is **not yet demonstrated** |
| Real rollback demo | **Done**: `docs/evidence/11.4_rollback.txt` (v2 to v1, tag `rolled_back_from=2`). The API still has to be restarted to load v1 |
| Failed-gate demo | **Done** with a real candidate that scored below the champion (0.4282 against 0.4493): `docs/evidence/11.4_failed_gate.txt`. Nothing was registered and `@champion` stayed at v1. The 0.99 variant in section 4 has not been run on the shared experiment; a candidate below the champion shows the same behaviour |

## 6. Known limitation of the gate (found during the rollback demo)

`src/models/evaluate.py` compares a new model's score with the champion's **logged** score. If the data changed since the
champion was trained, the two scores come from different test periods. On 2026-12-07 this promoted v2 (0.5264) over v1 (logged 0.4493),
although on the same new test split v1 scores 0.5347 and v2 0.5264. `governance/model_comparison.py` scores both models on the same split
and showed the difference. Suggested fix, to agree with the team: have the gate recompute the champion on the current test split.
