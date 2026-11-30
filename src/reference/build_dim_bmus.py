'''The purpose of this script is to generate the dimension table for the BMUs (Balancing Mechanism Units) by combining data from the B1610 dataset, BMRA metadata, and NESO data.
The resulting dimension table will contain unique identifiers and lat lon coordinates.
This is important to find which BMUs we have enough information on, and can therefore use within our ML model.'''

import requests
import pandas as pd
from pathlib import Path
from datetime import datetime, timedelta

BMRA_METADATA_PATH = Path("data/0-Reference/bmra_metadata.parquet")
OUTPUT_PATH = Path("data/2-Silver/dim_bmus.parquet")


B1610_URL = "https://data.elexon.co.uk/bmrs/api/v1/datasets/B1610"
NESO_URL = "https://api.neso.energy/api/3/action/datastore_search_sql"

def get_b1610_bmus():
    """Retrieve the unique BMU IDs from the B1610 dataset for the last week's actual generation data."""
    settlement_date = (datetime.today() + timedelta(days=-7)).strftime("%Y-%m-%d")
    params = {
        "settlementDate": settlement_date,
        "settlementPeriod": 1,
        "format": "json"
    }
    #Send the request to Elexon API
    response = requests.get(B1610_URL, params=params, timeout=60)
    #Check if the request was successful
    response.raise_for_status()

    #Convert JSON to a DataFrame
    data = response.json()
    b1610 = pd.DataFrame(data)
    b1610 = pd.json_normalize(b1610.iloc[:,0])

    #Whitespace and numeric cleaning for relevant columns
    for col in ["bmUnit", "nationalGridBmUnitId"]:
        b1610[col] = b1610[col].astype("string").str.strip()

    b1610 = b1610.dropna(
        subset=["bmUnit", "nationalGridBmUnitId"]
    )
    #Return just the unique BMU IDs for last weeks actual generation data. 
    return b1610.drop_duplicates(
        subset=["nationalGridBmUnitId"]
    )[["bmUnit", "nationalGridBmUnitId"]]


def get_bmra_metadata_bmus(filename=BMRA_METADATA_PATH):
    '''Read the BMRA metadata parquet file and return a DataFrame with the relevant columns cleaned and filtered.'''

    df = pd.read_parquet(filename)

    bmra = df[["BMU ID", "Name", "Type", "lat", "lon"]].copy()

    for col in ["BMU ID", "Name", "Type"]:
        bmra[col] = bmra[col].astype("string").str.strip()

    bmra["lat"] = pd.to_numeric(bmra["lat"], errors="coerce")
    bmra["lon"] = pd.to_numeric(bmra["lon"], errors="coerce")

    bmra = bmra.dropna(
        subset=["BMU ID", "Name", "lat", "lon"]
    )

    bmra = bmra[
        bmra["lat"].between(-90, 90) &
        bmra["lon"].between(-180, 180)
    ]

    return bmra.drop_duplicates(subset=["BMU ID"])


def get_neso_bmus():
    '''NESO data is for the current day, so we will retrieve the BMU IDs for the next day's settlement date.'''

    settlement_date = (datetime.today() + timedelta(days=1)).strftime("%Y-%m-%d")

    sql_query = f'''
        SELECT DISTINCT "Generator_Name"
        FROM "90e581e9-2d7f-4eaa-8fe0-6e323ee0f5f7"
        WHERE "Datetime" = '{settlement_date}T00:00:00'
        ORDER BY "Generator_Name"
    '''

    response = requests.get(
        NESO_URL,
        params={"sql": sql_query},
        timeout=60
    )

    response.raise_for_status()

    records = response.json()["result"]["records"]
    neso = pd.DataFrame(records)

    neso["Generator_Name"] = (
        neso["Generator_Name"].astype("string").str.strip()
    )

    neso = neso.dropna(subset=["Generator_Name"])
    neso = neso[neso["Generator_Name"] != ""]

    return neso[["Generator_Name"]].drop_duplicates()


def build_dim_bmus():

    b1610 = get_b1610_bmus()
    bmra = get_bmra_metadata_bmus()
    neso = get_neso_bmus()

    # Match BMRA National Grid IDs to B1610 National Grid IDs
    merged = bmra.merge(
        b1610,
        left_on="BMU ID",
        right_on="bmUnit",
        how="inner"
    )

    # Match B1610 Elexon IDs to NESO Elexon IDs
    merged = merged.merge(
        neso,
        left_on="nationalGridBmUnitId",
        right_on="Generator_Name",
        how="inner"
    )

    dim_bmus = merged.rename(
        columns={
            "BMU ID": "Elexon BMU ID",
            "Generator_Name": "NESO BMU ID",
            "Name": "Site Name"
        }
    )

    dim_bmus = dim_bmus.drop(
        columns=["nationalGridBmUnitId", "bmUnit"]
    )

    return dim_bmus.reset_index(drop=True)


def save_dim_bmus(dim_bmus, output_path=OUTPUT_PATH):

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    dim_bmus.to_parquet(output_path, index=False)

    print(f"Saved {len(dim_bmus)} BMUs to {output_path}")
