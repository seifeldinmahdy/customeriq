"""CustomerIQ analytics pipeline."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_RAW = PROJECT_ROOT / "data" / "raw"
OUTPUTS = PROJECT_ROOT / "outputs"
PLOTS_DIR = OUTPUTS / "plots"
MODELS_DIR = OUTPUTS / "models"
SEGMENTS_JSON = OUTPUTS / "segments.json"

SNAPSHOT_DATE = "2018-10-01"
CHURN_INACTIVE_DAYS = 90
