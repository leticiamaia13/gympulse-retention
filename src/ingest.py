import sqlite3
from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_CSV_PATH = PROJECT_ROOT / "data" / "raw" / "gym_churn_us.csv"
DB_PATH = PROJECT_ROOT / "data" / "gym.db"
TABLE_NAME = "raw_gym_members"


def ingest_data() -> None:
    if not RAW_CSV_PATH.exists():
        raise FileNotFoundError(
            f"Raw CSV not found at {RAW_CSV_PATH}.\n"
            "Please download 'gym_churn_us.csv' from Kaggle and place it in data/raw/."
        )

    print(f"Reading raw data from: {RAW_CSV_PATH}")
    df = pd.read_csv(RAW_CSV_PATH, encoding="latin1")

    df.columns = (
        df.columns.str.strip()
        .str.lower()
        .str.replace(" ", "_", regex=False)
    )

    df.insert(0, "member_id", range(1, len(df) + 1))

    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(DB_PATH) as conn:
        df.to_sql(TABLE_NAME, conn, if_exists="replace", index=False)

        row_count = conn.execute(f"SELECT COUNT(*) FROM {TABLE_NAME}").fetchone()[0]
        churn_rate = conn.execute(f"SELECT AVG(churn) FROM {TABLE_NAME}").fetchone()[0]

    print(f"Successfully loaded {row_count:,} rows into '{TABLE_NAME}' at {DB_PATH}")
    print(f"Columns ({len(df.columns)}): {list(df.columns)}")
    print(f"Baseline Churn Rate: {churn_rate:.2%}")


if __name__ == "__main__":
    ingest_data()
