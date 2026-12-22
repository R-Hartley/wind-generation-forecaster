from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "data"

BRONZE_DIR = DATA_DIR / "1-bronze"
SILVER_DIR = DATA_DIR / "2-silver"
GOLD_DIR = DATA_DIR / "3-gold"

DIM_BMUS_PATH = SILVER_DIR / "dim_bmus.parquet"


DATA_START_DATE = "2019-02-01"
DATA_END_DATE = "2025-12-31"

TRAINING_START_DATE = "2019-02-01"
TRAINING_END_DATE = "2023-12-31"