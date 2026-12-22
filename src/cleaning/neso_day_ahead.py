from pathlib import Path
import pandas as pd

from src.config import BRONZE_DIR, SILVER_DIR
from src.reference.return_bmu_ids import load_NESO_bmu_ids

INPUT_DIR = BRONZE_DIR / "NESO Historic"
OUTPUT_DIR =  SILVER_DIR / "neso_day_ahead"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)



REQUIRED_COLUMNS = ["Datetime", "Settlement_Period", "Generator_Name", "Capacity", "Wind_Forecast", "Timestamp"]
OUTPUT_COLUMNS = ["settlement_end_time", "nat_grid_bmu_id", "operational_capacity", "neso_predicted_generation", "neso_prediction_timestamp"]

def clean_neso_dayahead(df, nat_grid_bmu_ids):
    """Clean and validate a NESO day-ahead batch."""

    # Check required columns
    missing_columns = set(REQUIRED_COLUMNS) - set(df.columns)
    if missing_columns:
        raise ValueError(f"Missing NESO day-ahead columns: {missing_columns}")

    df = df[REQUIRED_COLUMNS].copy()

    # Standardise identifiers
    df["nat_grid_bmu_id"] = df["Generator_Name"].astype("string").str.strip()

    df = df[df["nat_grid_bmu_id"].isin(nat_grid_bmu_ids)].copy()

    # Convert timestamps and quantities
    df["Datetime"] = pd.to_datetime(
        df["Datetime"], errors="coerce", utc=True
    )
    # Calculate half-hour end time - adding 30 min based on settlement period (1-48)
    df["settlement_end_time"] = df["Datetime"] + pd.to_timedelta((df["Settlement_Period"]) * 30, unit="minutes")

    df["operational_capacity"] = pd.to_numeric(df["Capacity"], errors="coerce")
    df["neso_predicted_generation"] = pd.to_numeric(df["Wind_Forecast"], errors="coerce")
    df["neso_prediction_timestamp"] = pd.to_datetime(
        df["Timestamp"], errors="coerce", utc=True
    )
    #Remove unneeded columns
    extra_columns = set(df.columns) - set(OUTPUT_COLUMNS)
    if extra_columns:
        df = df.drop(columns=extra_columns)

    df = df.dropna(subset=OUTPUT_COLUMNS)
    # Remove duplicate BMU / settlement-period records
    df = df.drop_duplicates(
        subset=["nat_grid_bmu_id", "settlement_end_time"],
        keep="last",
    )

    return df

def collate_neso_day_ahead():
    """Collate NESO day-ahead batches into a single DataFrame."""
    nat_grid_bmu_ids = set(load_NESO_bmu_ids())
    print(f"Filtering to {len(nat_grid_bmu_ids)} selected BMUs")

    for file in INPUT_DIR.glob("BMU forecast *.csv"):
        df = pd.read_csv(file)
        df = clean_neso_dayahead(df, nat_grid_bmu_ids)

        year = file.stem.split()[-1]

        output_file = OUTPUT_DIR / f"neso_day_ahead_{year}.parquet"
        df.to_parquet(output_file, index=False)
