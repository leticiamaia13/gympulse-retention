import sqlite3
from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DB_PATH = PROJECT_ROOT / "data" / "gym.db"
SQL_PATH = PROJECT_ROOT / "src" / "sql" / "03_feature_store.sql"


def build_abt() -> None:
    sql_script = SQL_PATH.read_text(encoding="utf-8")

    with sqlite3.connect(DB_PATH) as conn:
        conn.executescript(sql_script)
        df = pd.read_sql_query("SELECT * FROM abt_gym_churn", conn)

    null_total = int(df.isna().sum().sum())
    dup_ids = int(df["member_id"].duplicated().sum())

    print("\n" + "=" * 70)
    print("Analytical Base Table (abt_gym_churn) Built Successfully")
    print("=" * 70)
    print(f"Rows: {len(df):,} | Columns: {len(df.columns)}")
    print(f"Missing Values: {null_total} | Duplicate member_id: {dup_ids}")
    print(f"Target Churn Rate: {df['churn'].mean():.2%}")

    preview_cols = [
        "member_id",
        "freq_decay_ratio",
        "est_days_between_visits",
        "spend_per_month",
        "social_anchor_score",
        "persona_name",
        "churn",
    ]
    print("\nSample Engineered Features (First 5 Rows):")
    print(df[preview_cols].head().to_string(index=False))


if __name__ == "__main__":
    build_abt()
