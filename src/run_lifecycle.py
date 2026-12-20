import sqlite3
from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DB_PATH = PROJECT_ROOT / "data" / "gym.db"
SQL_PATH = PROJECT_ROOT / "src" / "sql" / "02_lifecycle.sql"


def build_lifecycle() -> None:
    sql_script = SQL_PATH.read_text(encoding="utf-8")

    with sqlite3.connect(DB_PATH) as conn:
        conn.executescript(sql_script)

        summary_query = """
        SELECT
            lifecycle_stage,
            COUNT(*) AS members,
            ROUND(COUNT(*) * 100.0 / (SELECT COUNT(*) FROM member_lifecycle), 1) AS pct_of_gym,
            SUM(churn) AS churned,
            ROUND(AVG(churn) * 100, 2) AS churn_rate_pct,
            ROUND(AVG(avg_class_frequency_current_month), 2) AS avg_curr_wk_visits
        FROM member_lifecycle
        GROUP BY lifecycle_stage
        ORDER BY lifecycle_stage;
        """
        df = pd.read_sql_query(summary_query, conn)

    print("\n" + "=" * 75)
    print("Member Lifecycle Distribution & Churn Rate")
    print("=" * 75)
    print(df.to_string(index=False))


if __name__ == "__main__":
    build_lifecycle()