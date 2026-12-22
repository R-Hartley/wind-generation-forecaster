from pathlib import Path
import pandas as pd

from src.config import BRONZE_DIR, SILVER_DIR


INPUT_DIR = BRONZE_DIR / "b1610"
OUTPUT_DIR =  SILVER_DIR / "b1610"

REQUIRED_COLUMNS = [
    "bmUnit",
    "nationalGridBmUnitId",
    "halfHourEndTime",
    "quantity",
]

def clean_b1610(df):
    """Clean and validate a B1610 batch."""

    # Check required columns
    missing_columns = set(REQUIRED_COLUMNS) - set(df.columns)
    if missing_columns:
        raise ValueError(f"Missing B1610 columns: {missing_columns}")

    df = df[REQUIRED_COLUMNS].copy()

    # Standardise identifiers
    for col in ["bmUnit", "nationalGridBmUnitId"]:
        df[col] = df[col].astype("string").str.strip()

    # Convert timestamps and quantities
    df["halfHourEndTime"] = pd.to_datetime(
        df["halfHourEndTime"], errors="coerce", utc=True
    )
    df["quantity"] = pd.to_numeric(df["quantity"], errors="coerce")

    # Remove records without essential values
    df = df.dropna(
        subset=[
            "bmUnit",
            "nationalGridBmUnitId",
            "halfHourEndTime",
            "quantity",
        ]
    )

    # Remove duplicate BMU / settlement-period records
    df = df.drop_duplicates(
        subset=["bmUnit", "halfHourEndTime"],
        keep="last",
    )

    return df


def collate_b1610():
    """Clean Bronze batches and produce one Silver file per year."""

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    files = sorted(INPUT_DIR.glob("*.parquet"))

    if not files:
        raise FileNotFoundError(f"No Bronze Parquet files found in {INPUT_DIR}")

    print(f"Found {len(files)} Bronze files")

    yearly_data = {}

    for file in files:
        print(f"Processing {file.name}")

        df = pd.read_parquet(file)

        # Clean each batch
        df = clean_b1610(df)

        print(f"  {len(df):,} clean records")

        # Split into calendar years
        for year, year_df in df.groupby(df["halfHourEndTime"].dt.year):
            print("year", year_df.head())
            if year not in yearly_data:
                yearly_data[year] = []

            yearly_data[year].append(year_df)

    # Combine and save yearly files
    for year, batches in sorted(yearly_data.items()):

        annual_df = pd.concat(batches, ignore_index=True)

        # Final deduplication across batch boundaries
        annual_df = annual_df.drop_duplicates(
            subset=["bmUnit", "halfHourEndTime"],
            keep="last",
        )

        annual_df = annual_df.sort_values(
            ["bmUnit", "halfHourEndTime"]
        ).reset_index(drop=True)

        output_file = OUTPUT_DIR / f"b1610_{year}.parquet"

        annual_df.to_parquet(output_file, engine="pyarrow", index=False)

        print(f"Saved {len(annual_df):,} rows to {output_file}")

    print("All yearly B1610 Silver files saved")
