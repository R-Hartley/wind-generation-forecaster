from pathlib import Path
import pandas as pd

from src.config import BRONZE_DIR, SILVER_DIR
from src.reference.return_bmu_ids import load_Elexon_bmu_ids

INPUT_DIR = BRONZE_DIR / "b1610"
OUTPUT_DIR =  SILVER_DIR / "b1610"

REQUIRED_COLUMNS = [
    "bmUnit",
    "nationalGridBmUnitId",
    "halfHourEndTime",
    "quantity",
]
OUTPUT_COLUMNS = [
    "bmu_id",
    "nat_grid_bmu_id",
    "settlement_end_time",
    "actual_generation",
]

def clean_b1610(df, bmu_ids):
    """Clean and validate a B1610 batch."""

    # Check required columns
    missing_columns = set(REQUIRED_COLUMNS) - set(df.columns)
    if missing_columns:
        raise ValueError(f"Missing B1610 columns: {missing_columns}")

    df = df[REQUIRED_COLUMNS].copy()

    # Standardise identifiers
    df["bmu_id"] = df["bmUnit"].astype("string").str.strip()
    df["nat_grid_bmu_id"] = df["nationalGridBmUnitId"].astype("string").str.strip()

    df = df[df["bmu_id"].isin(bmu_ids)].copy()

    # Convert timestamps and quantities
    df["settlement_end_time"] = pd.to_datetime(
        df["halfHourEndTime"], errors="coerce", utc=True
    )
    df["actual_generation"] = pd.to_numeric(df["quantity"], errors="coerce")


    # Remove records without essential values
    extra_columns = set(df.columns) - set(OUTPUT_COLUMNS)
    if extra_columns:
        df = df.drop(columns=extra_columns)

    df = df.dropna(
        subset=[
            "bmu_id",
            "nat_grid_bmu_id",
            "settlement_end_time",
            "actual_generation",
        ]
    )

    # Remove duplicate BMU / settlement-period records
    df = df.drop_duplicates(
        subset=["bmu_id", "settlement_end_time"],
        keep="last",
    )

    return df



def collate_b1610():
    """Clean Bronze batches and produce one Silver file per year."""
    bmu_ids = set(load_Elexon_bmu_ids())
    print(f"Filtering to {len(bmu_ids)} selected BMUs")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    files = sorted(INPUT_DIR.glob("*.parquet"))

    if not files:
        raise FileNotFoundError(f"No Bronze files found in {INPUT_DIR}")

    print(f"Found {len(files)} Bronze files")

    yearly_data = {}

    for file in files:

        df = pd.read_parquet(file)

        # Clean each batch
        df = clean_b1610(df, bmu_ids)

        # Assign midnight-ending periods to the previous year
        settlement_year = (
            df["settlement_end_time"] - pd.Timedelta(nanoseconds=1)
        ).dt.year
        # Group by settlement year
        for year, year_df in df.groupby(settlement_year):

            yearly_data.setdefault(year, []).append(year_df)

    # Combine and save yearly files
    for year, batches in sorted(yearly_data.items()):

        annual_df = pd.concat(batches, ignore_index=True)

        # Remove duplicates across batches
        annual_df = annual_df.drop_duplicates(
            subset=["bmu_id", "settlement_end_time"],
            keep="last",
        )

        # Sort chronologically, then by BMU
        annual_df = annual_df.sort_values(
            ["settlement_end_time", "bmu_id"]
        ).reset_index(drop=True)

        output_file = OUTPUT_DIR / f"b1610_{year}.parquet"

        annual_df.to_parquet(output_file, engine="pyarrow", index=False)

        print(f"Saved {len(annual_df):,} rows for {year}")

    print("All yearly B1610 files saved")

