from pathlib import Path
import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from sklearn.pipeline import Pipeline

from preprocessing import build_preprocessor, get_feature_lists, load_abt, split_data

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_ROOT / "models" / "champion_model.pkl"


def get_candidate_models() -> dict:
    models = {
        "LogisticRegression": LogisticRegression(max_iter=1000, random_state=42),
        "RandomForest": RandomForestClassifier(
            n_estimators=200, max_depth=8, random_state=42, n_jobs=-1
        ),
    }
    try:
        from lightgbm import LGBMClassifier
        models["LightGBM"] = LGBMClassifier(
            n_estimators=200, learning_rate=0.05, max_depth=6, random_state=42, verbose=-1
        )
    except Exception:
        # Fallback if macOS doesn't have libomp installed for LightGBM
        models["HistGradientBoosting"] = HistGradientBoostingClassifier(
            max_iter=200, learning_rate=0.05, max_depth=6, random_state=42
        )
    return models


def train_and_track() -> None:
    df = load_abt()
    num_cols, cat_cols = get_feature_lists(df)
    X_train, X_test, y_train, y_test = split_data(df)

    mlflow.set_tracking_uri(f"sqlite:///{PROJECT_ROOT / 'mlflow.db'}")
    mlflow.set_experiment("gympulse-churn-prediction")

    results = []
    best_auc = -1.0
    best_pipeline = None
    best_name = ""

    for name, estimator in get_candidate_models().items():
        preprocessor = build_preprocessor(num_cols, cat_cols)
        pipeline = Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("model", estimator),
            ]
        )

        with mlflow.start_run(run_name=name):
            pipeline.fit(X_train, y_train)

            y_pred = pipeline.predict(X_test)
            y_prob = pipeline.predict_proba(X_test)[:, 1]

            metrics = {
                "roc_auc": round(roc_auc_score(y_test, y_prob), 4),
                "precision": round(precision_score(y_test, y_pred), 4),
                "recall": round(recall_score(y_test, y_pred), 4),
                "f1": round(f1_score(y_test, y_pred), 4),
            }

            mlflow.log_param("model_type", name)
            mlflow.log_param("train_rows", len(X_train))
            mlflow.log_param("test_rows", len(X_test))
            mlflow.log_metrics(metrics)
            mlflow.sklearn.log_model(
            pipeline,
            name="model",
            serialization_format="cloudpickle",
        )


            results.append({"model": name, **metrics})

            if metrics["roc_auc"] > best_auc:
                best_auc = metrics["roc_auc"]
                best_pipeline = pipeline
                best_name = name

    results_df = pd.DataFrame(results).sort_values("roc_auc", ascending=False)

    print("\n" + "=" * 65)
    print("Model Comparison on Holdout Test Set (20%)")
    print("=" * 65)
    print(results_df.to_string(index=False))

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_pipeline, MODEL_PATH)
    print(f"\nChampion Model: {best_name} (ROC-AUC: {best_auc:.4f})")
    print(f"Saved champion pipeline to: {MODEL_PATH}")


if __name__ == "__main__":
    train_and_track()
