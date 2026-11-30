import time
from datetime import timedelta
from pathlib import Path

import pandas as pd
import requests


URL = "https://data.elexon.co.uk/bmrs/api/v1/datasets/B1610/stream"

DEFAULT_OUTPUT_DIR = Path("data/1-Bronze/b1610")


def fetch_b1610_batch(session, start, end, bmu_ids):
    """Retrieve one batch of B1610 records from the Elexon API."""

    params = [
        ("settlementDateFrom", start.strftime("%Y-%m-%dT%H:%MZ")),
        ("settlementDateTo", (end - timedelta(seconds=1)).strftime("%Y-%m-%dT%H:%M:%SZ"))
    ]

    params.extend([("bmUnit", bmu) for bmu in bmu_ids])

    response = session.get(URL, params=params, timeout=120)
    response.raise_for_status()

    records = response.json()

    return pd.json_normalize(records)


def save_b1610_batch(data, start, end, output_dir):
    """Save a B1610 batch as a Parquet file."""

    filename = (
        f"b1610_{start:%Y%m%d}_"
        f"{(end - timedelta(days=1)):%Y%m%d}.parquet"
    )

    output_path = output_dir / filename

    data.to_parquet(output_path, index=False)

    print(f"Saved {len(data):,} records to {output_path}")


def ingest_b1610(start_date, end_date, bmu_ids, output_dir=DEFAULT_OUTPUT_DIR):
    """Download and save B1610 data in seven-day batches."""

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    start = pd.Timestamp(start_date, tz="UTC")
    end = pd.Timestamp(end_date, tz="UTC")

    if start >= end:
        raise ValueError("start_date must be earlier than end_date")

    if not bmu_ids:
        raise ValueError("bmu_ids cannot be empty")

    current = start

    with requests.Session() as session:

        while current < end:

            batch_end = min(current + timedelta(days=7), end)

            print(f"Downloading {current.date()} to {batch_end.date()}")

            for attempt in range(3):

                try:
                    batch = fetch_b1610_batch(
                        session=session,
                        start=current,
                        end=batch_end,
                        bmu_ids=bmu_ids
                    )

                    save_b1610_batch(
                        data=batch,
                        start=current,
                        end=batch_end,
                        output_dir=output_dir
                    )

                    break

                except requests.RequestException as error:

                    if attempt == 2:
                        raise

                    wait_time = 2 ** (attempt + 1)

                    print(f"Request failed: {error}. Retrying in {wait_time}s...")
                    time.sleep(wait_time)

            current = batch_end
