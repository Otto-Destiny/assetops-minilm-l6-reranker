from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS_DIR = REPO_ROOT / "artifacts"
MODEL_ARTIFACTS_DIR = ARTIFACTS_DIR / "model"
METRICS_ARTIFACTS_DIR = ARTIFACTS_DIR / "metrics"
MODEL_RUNS_DIR = MODEL_ARTIFACTS_DIR / "runs"
METRICS_RUNS_DIR = METRICS_ARTIFACTS_DIR / "runs"

