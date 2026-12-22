import sqlite3
from pathlib import Path
import joblib
import pandas as pd

from preprocessing import DROP_COLS, load_abt

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DB_PATH = PROJECT_ROOT / "data" / "gym.db"
MODEL_PATH = PROJECT_ROOT / "models" / "champion_model.pkl"
OUTPUT_CSV = PROJECT_ROOT / "data" / "scored_members.csv"


def assign_risk_tier(prob: float) -> str:
    if prob >= 0.70:
        return "1_Critical_Risk"
    if prob >= 0.40:
        return "2_High_Risk"
    if prob >= 0.15:
        return "3_Medium_Risk"
    return "4_Low_Risk"


def recommend_action(row: pd.Series) -> str:
    tier = row["risk_tier"]
    if tier in ("1_Critical_Risk", "2_High_Risk"):
        if row["is_ghost_member"] == 1:
            return "Urgent 'We Miss You' Call + Free Goal-Reset PT Session"
        if row["lifetime"] <= 2:
            return "Week 2 Floor Orientation + Free Beginner Group Class"
        if row["is_isolated_solo"] == 1:
            return "Community Hook: 2 Free Guest Passes (Bring a Friend)"
        return "Targeted 6-Month Renewal Discount Offer"
    if tier == "3_Medium_Risk":
        return "Automated Check-In Email + Off-Peak Class Invite"
    return "Healthy Member: Invite to Referral Program (Promo Friends)"


def run_batch_prediction() -> None:
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Champion model not found at {MODEL_PATH}. Run src/train.py first.")

    df = load_abt()
    model = joblib.load(MODEL_PATH)

    X = df.drop(columns=DROP_COLS)
    df["churn_probability"] = model.predict_proba(X)[:, 1].round(4)
    df["risk_tier"] = df["churn_probability"].apply(assign_risk_tier)
    df["recommended_action"] = df.apply(recommend_action, axis=1)

    # Save to SQLite and export CSV for Tableau Desktop
    with sqlite3.connect(DB_PATH) as conn:
        df.to_sql("scored_members", conn, if_exists="replace", index=False)

    df.to_csv(OUTPUT_CSV, index=False)

    summary = (
        df.groupby("risk_tier")
        .agg(
            members=("member_id", "count"),
            avg_churn_prob=("churn_probability", "mean"),
            actual_churn_rate=("churn", "mean"),
            avg_extra_spend=("avg_additional_charges_total", "mean"),
        )
        .reset_index()
    )
    summary["avg_churn_prob"] = (summary["avg_churn_prob"] * 100).round(1)
    summary["actual_churn_rate"] = (summary["actual_churn_rate"] * 100).round(1)
    summary["avg_extra_spend"] = summary["avg_extra_spend"].round(2)

    print("\n" + "=" * 75)
    print("Batch Scoring Complete — Member Risk Tiers")
    print("=" * 75)
    print(summary.to_string(index=False))
    print(f"\nExported Tableau-ready dataset to: {OUTPUT_CSV}")


if __name__ == "__main__":
    run_batch_prediction()
