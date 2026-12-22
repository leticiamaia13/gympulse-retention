import sqlite3
from pathlib import Path
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DB_PATH = PROJECT_ROOT / "data" / "gym.db"

TARGET_COL = "churn"
DROP_COLS = ["member_id", "cluster_id", TARGET_COL]
CATEGORICAL_COLS = ["lifecycle_stage", "persona_name"]


def load_abt() -> pd.DataFrame:
    with sqlite3.connect(DB_PATH) as conn:
        return pd.read_sql_query("SELECT * FROM abt_gym_churn", conn)


def get_feature_lists(df: pd.DataFrame) -> tuple[list[str], list[str]]:
    num_cols = [
        col for col in df.columns
        if col not in DROP_COLS and col not in CATEGORICAL_COLS
    ]
    return num_cols, CATEGORICAL_COLS


def split_data(df: pd.DataFrame, test_size: float = 0.2, random_state: int = 42):
    X = df.drop(columns=DROP_COLS)
    y = df[TARGET_COL]

    # Stratify by both churn and contract_period so all contract tiers stay balanced
    strat_key = df["contract_period"].astype(str) + "_" + y.astype(str)

    return train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=strat_key
    )


def build_preprocessor(num_cols: list[str], cat_cols: list[str]) -> ColumnTransformer:
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, num_cols),
            ("cat", categorical_transformer, cat_cols),
        ]
    )
