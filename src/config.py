from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "data"

DIM_BMUS_PATH = DATA_DIR / "2-silver" / "dim_bmus.parquet"

BRONZE_DIR = DATA_DIR / "1-bronze"
