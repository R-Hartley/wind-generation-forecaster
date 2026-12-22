
from pathlib import Path
import pandas as pd

from src.config import SILVER_DIR, DATA_DIR, TRAINING_START_DATE, TRAINING_END_DATE


B1610_DIR = SILVER_DIR / "b1610"
NESO_DIR = SILVER_DIR / "neso_day_ahead"
GOLD_DIR = DATA_DIR / "3-Gold" / "ml_training_dataset_1"



JOIN_COLUMNS = [
    "nat_grid_bmu_id",
    "settlement_end_time",
]

B1610_COLUMNS = [
    "bmu_id",
    "nat_grid_bmu_id",
    "settlement_end_time",
    "actual_generation",
]

NESO_COLUMNS = [
    "nat_grid_bmu_id",
    "settlement_end_time",
    "operational_capacity",
    "neso_predicted_generation",
    "neso_prediction_timestamp",
]


def build_ml_dataset_1():

    GOLD_DIR.mkdir(parents=True, exist_ok=True)
    start_year = TRAINING_START_DATE.split("-")[0]
    end_year = TRAINING_END_DATE.split("-")[0]
    for year in range(int(start_year), int(end_year) + 1):

        print(f"\nProcessing {year}...")

        b1610_file = B1610_DIR / f"b1610_{year}.parquet"
        neso_file = NESO_DIR / f"neso_day_ahead_{year}.parquet"

        if not b1610_file.exists():
            raise FileNotFoundError(b1610_file)

        if not neso_file.exists():
            raise FileNotFoundError(neso_file)

        # Read only required columns
        b1610 = pd.read_parquet(
            b1610_file,
            columns=B1610_COLUMNS,
        )

        neso = pd.read_parquet(
            neso_file,
            columns=NESO_COLUMNS,
        )

        # Filter date range
        start = pd.Timestamp(f"{year}-01-01", tz="UTC")
        end = pd.Timestamp(f"{year + 1}-01-01", tz="UTC")

        if year == int(start_year):
            start = pd.Timestamp(TRAINING_START_DATE, tz="UTC")

        b1610 = b1610[
            (b1610["settlement_end_time"] >= start)
            & (b1610["settlement_end_time"] < end)
        ]

        neso = neso[
            (neso["settlement_end_time"] >= start)
            & (neso["settlement_end_time"] < end)
        ]

        # Check join key uniqueness
        for name, df in [("B1610", b1610), ("NESO", neso)]:
            if df.duplicated(JOIN_COLUMNS).any():
                raise ValueError(
                    f"Duplicate join keys found in {name} for {year}"
                )

        # Join actual generation with NESO forecast and capacity
        gold = b1610.merge(
            neso,
            on=JOIN_COLUMNS,
            how="inner",
            validate="one_to_one",
        )

        # Sort chronologically
        gold = gold.sort_values(
            ["settlement_end_time", "bmu_id"]
        ).reset_index(drop=True)

        # Validate final composite key
        if gold.duplicated(
            ["bmu_id", "settlement_end_time"]
        ).any():
            raise ValueError(
                f"Duplicate BMU / settlement records in Gold {year}"
            )

        # Save yearly Gold dataset
        output_file = GOLD_DIR / f"ml_training_dataset_1_{year}.parquet"

        gold.to_parquet(
            output_file,
            engine="pyarrow",
            index=False,
        )

        print(f"Saved {len(gold):,} rows to {output_file}")

        # Release memory before next year
        del b1610, neso, gold

    print("\nGold dataset 1 successfully built.")



