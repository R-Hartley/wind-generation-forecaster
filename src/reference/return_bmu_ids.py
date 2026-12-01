import pandas as pd

from src.config import DIM_BMUS_PATH


def load_Elexon_bmu_ids():
    """Load the BMU identifiers used by the forecasting project."""

    if not DIM_BMUS_PATH.exists():
        raise FileNotFoundError(
            f"BMU reference data not found: {DIM_BMUS_PATH}. "
            "Run the BMU reference data preparation first."
        )

    dim_bmus = pd.read_parquet(DIM_BMUS_PATH)
    print(dim_bmus)
    bmu_ids = (
        dim_bmus["Elexon BMU ID"]
        .dropna()
        .unique()
        .tolist()
    )

    if not bmu_ids:
        raise ValueError("No BMU IDs found in reference data.")

    return bmu_ids


def load_NESO_bmu_ids():
    """Load the NESO BMU identifiers used by the forecasting project."""

    if not DIM_BMUS_PATH.exists():
        raise FileNotFoundError(
            f"BMU reference data not found: {DIM_BMUS_PATH}. "
            "Run the BMU reference data preparation first."
        )

    dim_bmus = pd.read_parquet(DIM_BMUS_PATH)

    bmu_ids = (
        dim_bmus["NESO BMU ID"]
        .dropna()
        .unique()
        .tolist()
    )

    if not bmu_ids:
        raise ValueError("No BMU IDs found in reference data.")

    return bmu_ids
