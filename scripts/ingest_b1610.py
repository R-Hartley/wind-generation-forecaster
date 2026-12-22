from src.ingestion.b1610 import ingest_b1610   
from src.reference.return_bmu_ids import load_Elexon_bmu_ids
from src.config import BRONZE_DIR, DATA_START_DATE, DATA_END_DATE

def main():
    bmu_ids = load_Elexon_bmu_ids()
    print(f"Loaded {len(bmu_ids)} BMU IDs from reference data."
    )
    ingest_b1610(DATA_START_DATE, DATA_END_DATE, bmu_ids)



if __name__ == "__main__":
    main()