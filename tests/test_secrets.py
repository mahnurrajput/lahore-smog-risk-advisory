"""No credentials in Git (Module 11.2).

Real values live in .env (local), GitHub Secrets (CI) and AWS Secrets Manager / a K8s Secret (runtime).
These tests fail if a secret-looking value is committed or if .env stops being ignored.
"""

import re
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SECRET_NAMES = (
    "OPENAQ_API_KEY",
    "MLFLOW_TRACKING_URI",
    "MLFLOW_TRACKING_USERNAME",
    "MLFLOW_TRACKING_PASSWORD",
    "AWS_ACCESS_KEY_ID",
    "AWS_SECRET_ACCESS_KEY",
    "AWS_REGION",
    "APP_ENV",
)
# Shapes of real credentials. Placeholders such as "..." or "<TOKEN>" do not match.
PATTERNS = {
    "AWS access key id": re.compile(r"\b(AKIA|ASIA)[0-9A-Z]{16}\b"),
    "private key": re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
    "40-char hex token": re.compile(r"(?i)(token|password|secret|api_key)\W{1,4}[0-9a-f]{40}\b"),
}
BINARY = {".png", ".jpg", ".jpeg", ".gif", ".parquet", ".pkl", ".joblib", ".db", ".html"}


def tracked_files():
    try:
        out = subprocess.run(
            ["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=True
        ).stdout
    except (OSError, subprocess.CalledProcessError):
        pytest.skip("git is not available here, so tracked files cannot be listed")
    return [ROOT / p for p in out.splitlines() if Path(p).suffix.lower() not in BINARY]


def test_env_file_is_not_tracked_and_is_ignored():
    gitignore = (ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
    assert ".env" in gitignore
    assert "*.pem" in gitignore
    tracked = {p.name for p in tracked_files()}
    assert ".env" not in tracked
    assert "config.local" not in tracked


def test_env_example_lists_every_secret_name_with_an_empty_value():
    text = (ROOT / ".env.example").read_text(encoding="utf-8-sig")
    values = dict(
        line.split("=", 1) for line in text.splitlines() if "=" in line and not line.startswith("#")
    )
    assert set(values) == set(SECRET_NAMES)
    assert all(v.strip() == "" for v in values.values())


def test_no_credential_shaped_values_in_tracked_files():
    hits = []
    for path in tracked_files():
        if path.name == "test_secrets.py":
            continue
        try:
            text = path.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        for label, pattern in PATTERNS.items():
            if pattern.search(text):
                hits.append(f"{path.relative_to(ROOT)}: {label}")
    assert not hits, "possible credential committed:\n" + "\n".join(hits)
