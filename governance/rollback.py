"""Move @champion back to the previous model version (Module 11.4).

Only versions that passed the quality gate are ever registered (evaluate.py),
so the previous version is always a model that was good enough to be champion.

This only moves the alias in the MLflow registry. The running API loads
@champion at start-up, so afterwards restart it by hand:
  ECS:         run the "Deploy" workflow by hand (Actions > Deploy > Run workflow, image_tag latest)
  Kubernetes:  kubectl rollout restart deployment/lahore-smog-api

Usage:
    python -m governance.rollback --dry-run          # show what would change
    python -m governance.rollback                    # champion -> previous version
    python -m governance.rollback --to-version 3     # champion -> a chosen version
"""

import argparse
import logging
import sys

from mlflow import MlflowClient
from mlflow.exceptions import MlflowException

from src.data.ingest_weather import load_config
from src.models.train import load_mlflow_env

log = logging.getLogger(__name__)


def pick_target_version(version_numbers, current, to_version=None):
    """The version to roll back to.

    to_version given -> it must exist and differ from the current champion.
    Otherwise -> the highest version lower than current. Raises ValueError if there is none.
    """
    versions = sorted(int(v) for v in version_numbers)
    if to_version is not None:
        if int(to_version) not in versions:
            raise ValueError(f"version {to_version} does not exist (available: {versions})")
        if int(to_version) == int(current):
            raise ValueError(f"version {to_version} is already the champion")
        return int(to_version)
    older = [v for v in versions if v < int(current)]
    if not older:
        raise ValueError(f"no version older than {current}, nothing to roll back to")
    return older[-1]


def rollback(name, alias, to_version=None, dry_run=False, client=None):
    """Move the alias. Returns (from_version, to_version)."""
    client = client or MlflowClient()
    current = int(client.get_model_version_by_alias(name, alias).version)
    versions = [mv.version for mv in client.search_model_versions(f"name='{name}'")]
    target = pick_target_version(versions, current, to_version)

    if dry_run:
        log.info("DRY RUN: would move %s@%s from version %s to version %s", name, alias, current, target)
        return current, target

    client.set_registered_model_alias(name, alias, str(target))
    client.set_model_version_tag(name, str(target), "rolled_back_from", str(current))
    log.info("ROLLED BACK %s@%s: version %s -> version %s", name, alias, current, target)
    return current, target


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--to-version", type=int, help="roll back to this version instead of the previous one")
    parser.add_argument("--dry-run", action="store_true", help="show the change without making it")
    args = parser.parse_args()

    load_mlflow_env()
    cfg = load_config()
    try:
        rollback(cfg["mlflow"]["registered_model_name"], cfg["mlflow"]["champion_alias"], args.to_version, args.dry_run)
    except (ValueError, MlflowException) as exc:
        log.error("%s", exc)
        sys.exit(1)
    if not args.dry_run:
        log.info("Now restart the API so it loads the new champion (see this file's docstring).")


if __name__ == "__main__":
    main()
