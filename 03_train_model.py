import os
import json
import joblib
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, r2_score

DATA_DIR = "data"
MODELS_DIR = "models"
os.makedirs(MODELS_DIR, exist_ok=True)

INPUT_PATH = os.path.join(DATA_DIR, "master_with_index.csv")
MODEL_PATH = os.path.join(MODELS_DIR, "wait_time_model.joblib")
METRICS_PATH = os.path.join(MODELS_DIR, "model_metrics.json")

NUMERIC_FEATURES = [
    "beds_per_1000",
    "icu_occupancy_pct",
    "doctors_per_1000",
    "nurses_per_1000",
    "vacancy_rate_pct",
    "burnout_index",
    "health_spend_per_capita_usd",
    "respiratory_illness_pct",
]

CATEGORICAL_FEATURES = [
    "pandemic_phase",
    "area_type",
    "income_group",
]

TARGET = "elective_wait_weeks"


def build_preprocessor() -> ColumnTransformer:
    """
    StandardScaler scales numeric columns (helps LinearRegression treat features fairly),
    while OneHotEncoder converts text categories into 0/1 indicator columns.
    """
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
        ]
    )


def train_and_compare_models():
    df = pd.read_csv(INPUT_PATH)
    model_df = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES + [TARGET]].dropna()

    X = model_df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    y = model_df[TARGET]

    # Same 80/20 split for all 3 models so the comparison is 100% fair
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42
    )

    candidate_models = {
        "LinearRegression": LinearRegression(),
        "RandomForestRegressor": RandomForestRegressor(n_estimators=150, random_state=42, n_jobs=-1),
        "GradientBoostingRegressor": GradientBoostingRegressor(n_estimators=150, learning_rate=0.1, random_state=42),
    }

    comparison_results = {}
    trained_pipelines = {}

    print("=== MODEL BENCHMARK (80/20 Train-Test Split) ===")
    for name, estimator in candidate_models.items():
        pipe = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                ("regressor", estimator),
            ]
        )
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)

        mae = round(float(mean_absolute_error(y_test, y_pred)), 3)
        r2 = round(float(r2_score(y_test, y_pred)), 4)

        comparison_results[name] = {"mae_weeks": mae, "r2_score": r2}
        trained_pipelines[name] = pipe
        print(f"  {name:<26} -> MAE: {mae} weeks | R²: {r2}")

    # Pick the model with the lowest Mean Absolute Error (MAE)
    best_model_name = min(comparison_results, key=lambda k: comparison_results[k]["mae_weeks"])
    best_pipeline = trained_pipelines[best_model_name]
    best_metrics = comparison_results[best_model_name]

    print(f"\nWinner: {best_model_name} (Lowest MAE = {best_metrics['mae_weeks']} weeks)")

    # Extract feature importances if the winning model supports them (tree-based models)
    top_drivers = {}
    regressor_step = best_pipeline.named_steps["regressor"]
    if hasattr(regressor_step, "feature_importances_"):
        ohe_names = list(
            best_pipeline.named_steps["preprocessor"]
            .named_transformers_["cat"]
            .get_feature_names_out(CATEGORICAL_FEATURES)
        )
        all_names = NUMERIC_FEATURES + ohe_names
        importances = regressor_step.feature_importances_
        top_drivers = dict(
            sorted(
                {n: round(float(imp), 4) for n, imp in zip(all_names, importances)}.items(),
                key=lambda x: x[1],
                reverse=True,
            )[:8]
        )

    # Save the winning pipeline to disk (04_api.py loads this automatically!)
    joblib.dump(best_pipeline, MODEL_PATH)

    metrics_summary = {
        "target": TARGET,
        "selected_model": best_model_name,
        "train_rows": len(X_train),
        "test_rows": len(X_test),
        "all_model_benchmarks": comparison_results,
        "winner_metrics": best_metrics,
        "top_drivers_importance": top_drivers,
    }
    with open(METRICS_PATH, "w") as f:
        json.dump(metrics_summary, f, indent=2)

    print(f"Saved winning model to: {MODEL_PATH}")
    print(f"Saved benchmark report to: {METRICS_PATH}")
    return best_pipeline, df


if __name__ == "__main__":
    train_and_compare_models()
