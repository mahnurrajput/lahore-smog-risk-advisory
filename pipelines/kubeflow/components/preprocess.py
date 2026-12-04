"""Preprocess component (Module 7.2).

1. dvc pull data/processed/features.parquet from DagsHub. The login comes from the
   dagshub-credentials Secret (env vars), set only inside the pod.
2. Check the pulled data is the version the pipeline was started with (dvc_hash).
3. Training data from the Feast offline store (src.feature_store.offline_store).
4. Time split (src.models.train.time_split, settings from configs/model_params.yaml).

Outputs: features (the pulled features.parquet, reused by evaluate), train_data, test_data.
"""

from kfp import dsl
from kfp.dsl import Dataset, Output

from pipelines.kubeflow.components import ML_IMAGE


@dsl.component(base_image=ML_IMAGE, install_kfp_package=False)
def preprocess(
    dvc_hash: str,
    features: Output[Dataset],
    train_data: Output[Dataset],
    test_data: Output[Dataset],
):
    import logging
    import os
    import shutil
    import subprocess

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    log = logging.getLogger("preprocess")
    os.chdir("/app")

    from src.data.ingest_weather import load_config
    from src.feature_store.offline_store import get_training_data
    from src.models.train import dvc_hash as lock_hash
    from src.models.train import load_model_params, time_split

    cfg = load_config()
    params = load_model_params()
    features_path = cfg["paths"]["features"]

    # The image's dvc.lock must describe the data version this run was started for
    image_hash = lock_hash(features_path)
    if dvc_hash != "unknown" and dvc_hash != image_hash:
        raise ValueError(
            f"dvc_hash {dvc_hash} does not match the image's dvc.lock ({image_hash}): "
            "rebuild the lahore-smog-ml image from the current commit"
        )

    # DagsHub login for DVC: same user/token as MLflow, written to the pod's config.local only
    for option, env_var in [("user", "MLFLOW_TRACKING_USERNAME"), ("password", "MLFLOW_TRACKING_PASSWORD")]:
        subprocess.run(["dvc", "remote", "modify", "--local", "origin", option, os.environ[env_var]], check=True)
    subprocess.run(["dvc", "remote", "modify", "--local", "origin", "auth", "basic"], check=True)
    subprocess.run(["dvc", "pull", features_path], check=True)
    log.info("Pulled %s (md5 %s)", features_path, image_hash)

    # Register the feature view so the Feast offline store can read the data
    subprocess.run(
        ["feast", "-c", cfg["feast"]["repo_path"], "apply"],
        check=True, env={**os.environ, "PYTHONPATH": "/app"},
    )

    df = get_training_data(cfg)
    train, test = time_split(df, params["split"]["test_days"], params["split"]["gap_days"])
    log.info("Train: %d rows (until %s), test: %d rows (from %s)",
             len(train), train["timestamp"].max(), len(test), test["timestamp"].min())

    shutil.copy(features_path, features.path)
    train.to_parquet(train_data.path, index=False)
    test.to_parquet(test_data.path, index=False)
