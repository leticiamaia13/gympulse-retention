import sqlite3
from pathlib import Path
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DB_PATH = PROJECT_ROOT / "data" / "gym.db"

CLUSTER_FEATURES = [
    "avg_class_frequency_current_month",
    "avg_additional_charges_total",
    "lifetime",
    "group_visits",
]


def run_segmentation(n_clusters: int = 4) -> None:
    with sqlite3.connect(DB_PATH) as conn:
        df = pd.read_sql_query(
            """
            SELECT
                r.member_id,
                r.avg_class_frequency_current_month,
                r.avg_additional_charges_total,
                r.lifetime,
                r.group_visits,
                r.contract_period,
                r.churn,
                l.lifecycle_stage
            FROM raw_gym_members r
            JOIN member_lifecycle l ON r.member_id = l.member_id
            """,
            conn,
        )

    # Scale features so spend ($150) doesn't overpower visits (2.0) or group_visits (0/1)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(df[CLUSTER_FEATURES])

    # Fit K-Means clustering
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    df["cluster_id"] = kmeans.fit_predict(X_scaled)

    # Summarize each cluster so we can inspect & name the personas
    summary = (
        df.groupby("cluster_id")
        .agg(
            members=("member_id", "count"),
            avg_wk_visits=("avg_class_frequency_current_month", "mean"),
            avg_extra_spend=("avg_additional_charges_total", "mean"),
            avg_tenure_mo=("lifetime", "mean"),
            group_class_pct=("group_visits", lambda s: s.mean() * 100),
            churn_rate_pct=("churn", lambda s: s.mean() * 100),
        )
        .round(2)
        .reset_index()
        .sort_values("churn_rate_pct", ascending=False)
    )

    print("\n" + "=" * 85)
    print(f"K-Means Behavioral Personas (k={n_clusters}) — Sorted by Churn Risk")
    print("=" * 85)
    print(summary.to_string(index=False))
    PERSONA_MAP = {
        2: "Solo At-Risk Newcomers",
        1: "Group Class Enthusiasts",
        0: "High-Spend Solo Regulars",
        3: "Gym Veterans",
    }
    df["persona_name"] = df["cluster_id"].map(PERSONA_MAP)

    
    # Save segment assignments back to SQLite
    out_df = df[["member_id", "lifecycle_stage", "cluster_id", "persona_name"]]
    with sqlite3.connect(DB_PATH) as conn:
        out_df.to_sql("member_segments", conn, if_exists="replace", index=False)

    print(f"\nSaved {len(out_df):,} member segments to 'member_segments' in {DB_PATH}")


if __name__ == "__main__":
    run_segmentation(n_clusters=4)

