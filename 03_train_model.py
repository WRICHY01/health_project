# import os
# import json
# import joblib
# import pandas as pd
# import numpy as np
# from sklearn.model_selection import train_test_split
# from sklearn.linear_model import LinearRegression
# from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
# from sklearn.compose import ColumnTransformer
# from sklearn.preprocessing import OneHotEncoder, StandardScaler
# from sklearn.pipeline import Pipeline
# from sklearn.metrics import mean_absolute_error, r2_score

# DATA_DIR = "data"
# MODELS_DIR = "models"
# os.makedirs(MODELS_DIR, exist_ok=True)

# INPUT_PATH = os.path.join(DATA_DIR, "master_with_index.csv")
# MODEL_PATH = os.path.join(MODELS_DIR, "wait_time_model.joblib")
# METRICS_PATH = os.path.join(MODELS_DIR, "model_metrics.json")

# NUMERIC_FEATURES = [
#     "beds_per_1000",
#     "icu_occupancy_pct",
#     "doctors_per_1000",
#     "nurses_per_1000",
#     "vacancy_rate_pct",
#     "burnout_index",
#     "health_spend_per_capita_usd",
#     "respiratory_illness_pct",
# ]

# CATEGORICAL_FEATURES = [
#     "pandemic_phase",
#     "area_type",
#     "income_group",
# ]

# TARGET = "elective_wait_weeks"


# def build_preprocessor() -> ColumnTransformer:
#     """
#     StandardScaler scales numeric columns (helps LinearRegression treat features fairly),
#     while OneHotEncoder converts text categories into 0/1 indicator columns.
#     """
#     return ColumnTransformer(
#         transformers=[
#             ("num", StandardScaler(), NUMERIC_FEATURES),
#             ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
#         ]
#     )


# def train_and_compare_models():
#     df = pd.read_csv(INPUT_PATH)
#     model_df = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES + [TARGET]].dropna()

#     X = model_df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
#     y = model_df[TARGET]

#     # Same 80/20 split for all 3 models so the comparison is 100% fair
#     X_train, X_test, y_train, y_test = train_test_split(
#         X, y, test_size=0.20, random_state=42
#     )

#     candidate_models = {
#         "LinearRegression": LinearRegression(),
#         "RandomForestRegressor": RandomForestRegressor(n_estimators=150, random_state=42, n_jobs=-1),
#         "GradientBoostingRegressor": GradientBoostingRegressor(n_estimators=150, learning_rate=0.1, random_state=42),
#     }

#     comparison_results = {}
#     trained_pipelines = {}

#     print("=== MODEL BENCHMARK (80/20 Train-Test Split) ===")
#     for name, estimator in candidate_models.items():
#         pipe = Pipeline(
#             steps=[
#                 ("preprocessor", build_preprocessor()),
#                 ("regressor", estimator),
#             ]
#         )
#         pipe.fit(X_train, y_train)
#         y_pred = pipe.predict(X_test)

#         mae = round(float(mean_absolute_error(y_test, y_pred)), 3)
#         r2 = round(float(r2_score(y_test, y_pred)), 4)

#         comparison_results[name] = {"mae_weeks": mae, "r2_score": r2}
#         trained_pipelines[name] = pipe
#         print(f"  {name:<26} -> MAE: {mae} weeks | R²: {r2}")

#     # Pick the model with the lowest Mean Absolute Error (MAE)
#     best_model_name = min(comparison_results, key=lambda k: comparison_results[k]["mae_weeks"])
#     best_pipeline = trained_pipelines[best_model_name]
#     best_metrics = comparison_results[best_model_name]

#     print(f"\nWinner: {best_model_name} (Lowest MAE = {best_metrics['mae_weeks']} weeks)")

#     # Extract feature importances if the winning model supports them (tree-based models)
#     top_drivers = {}
#     regressor_step = best_pipeline.named_steps["regressor"]
#     if hasattr(regressor_step, "feature_importances_"):
#         ohe_names = list(
#             best_pipeline.named_steps["preprocessor"]
#             .named_transformers_["cat"]
#             .get_feature_names_out(CATEGORICAL_FEATURES)
#         )
#         all_names = NUMERIC_FEATURES + ohe_names
#         importances = regressor_step.feature_importances_
#         top_drivers = dict(
#             sorted(
#                 {n: round(float(imp), 4) for n, imp in zip(all_names, importances)}.items(),
#                 key=lambda x: x[1],
#                 reverse=True,
#             )[:8]
#         )

#     # Save the winning pipeline to disk (04_api.py loads this automatically!)
#     joblib.dump(best_pipeline, MODEL_PATH)

#     metrics_summary = {
#         "target": TARGET,
#         "selected_model": best_model_name,
#         "train_rows": len(X_train),
#         "test_rows": len(X_test),
#         "all_model_benchmarks": comparison_results,
#         "winner_metrics": best_metrics,
#         "top_drivers_importance": top_drivers,
#     }
#     with open(METRICS_PATH, "w") as f:
#         json.dump(metrics_summary, f, indent=2)

#     print(f"Saved winning model to: {MODEL_PATH}")
#     print(f"Saved benchmark report to: {METRICS_PATH}")
#     return best_pipeline, df


# if __name__ == "__main__":
#     train_and_compare_models()


import os
import json
import joblib
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import GroupKFold, cross_val_score
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, r2_score

from config import (
    MODELS_DIR, MASTER_CSV, MODEL_FILE, METRICS_FILE,
    NUMERIC_FEATURES, CATEGORICAL_FEATURES, ALL_FEATURES, TARGET,
    TRAIN_END_YEAR, TEST_YEAR,
)

os.makedirs(MODELS_DIR, exist_ok=True)


def build_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
        ]
    )


def direction_check(pipe: Pipeline, df: pd.DataFrame) -> dict:
    """
    FIX 3: sanity-check the simulator. For every system's latest quarter, apply
    three policy changes and measure the AVERAGE change in predicted wait (weeks).
    A sensible model should show: more nurses -> lower wait, more beds -> lower wait,
    fewer vacancies -> lower wait.
    """
    latest = df.sort_values("year_quarter").groupby("system_id").tail(1)
    X = latest[ALL_FEATURES]
    base = pipe.predict(X)

    scenarios = {
        "nurses_+20pct": ("nurses_per_1000", lambda s: s * 1.20),
        "beds_+20pct": ("beds_per_1000", lambda s: s * 1.20),
        "vacancy_-5pp": ("vacancy_rate_pct", lambda s: (s - 5.0).clip(lower=0.0)),
    }
    deltas = {}
    for name, (col, fn) in scenarios.items():
        Xs = X.copy()
        Xs[col] = fn(Xs[col])
        deltas[name] = round(float((pipe.predict(Xs) - base).mean()), 3)

    # Passes if nothing makes waits worse and the overall effect is a real reduction
    passes = all(d <= 0.05 for d in deltas.values()) and sum(deltas.values()) < -0.01
    return {"avg_change_weeks": deltas, "direction_ok": bool(passes)}


def train_and_compare_models():
    df = pd.read_csv(MASTER_CSV)
    df = df.dropna(subset=ALL_FEATURES + [TARGET, "year"])

    # FIX 1a: time-based split. Train on the past, test on the final year,
    # so no near-duplicate rows from the same system/year leak across the split.
    train_df = df[df["year"] <= TRAIN_END_YEAR]
    test_df = df[df["year"] == TEST_YEAR]
    assert len(test_df) > 0, f"No rows for test year {TEST_YEAR}"

    X_train, y_train = train_df[ALL_FEATURES], train_df[TARGET]
    X_test, y_test = test_df[ALL_FEATURES], test_df[TARGET]

    candidates = {
        "LinearRegression": LinearRegression(),
        "RandomForestRegressor": RandomForestRegressor(n_estimators=150, random_state=42, n_jobs=-1),
        "GradientBoostingRegressor": GradientBoostingRegressor(n_estimators=150, learning_rate=0.1, random_state=42),
    }

    results, pipelines = {}, {}
    print(f"=== BENCHMARK: train <= {TRAIN_END_YEAR} ({len(train_df)} rows), test = {TEST_YEAR} ({len(test_df)} rows) ===")

    for name, est in candidates.items():
        pipe = Pipeline([("preprocessor", build_preprocessor()), ("regressor", est)])
        pipe.fit(X_train, y_train)
        pred = pipe.predict(X_test)
        mae = round(float(mean_absolute_error(y_test, pred)), 3)
        r2 = round(float(r2_score(y_test, pred)), 4)

        # FIX 1b: grouped CV, whole health systems are held out together
        gkf = GroupKFold(n_splits=5)
        cv_mae = -cross_val_score(
            Pipeline([("preprocessor", build_preprocessor()), ("regressor", clone(est))]),
            df[ALL_FEATURES], df[TARGET],
            groups=df["system_id"], cv=gkf, scoring="neg_mean_absolute_error",
        )
        cv_mae_mean = round(float(cv_mae.mean()), 3)

        check = direction_check(pipe, df)
        results[name] = {
            "holdout_2024_mae_weeks": mae,
            "holdout_2024_r2": r2,
            "grouped_cv_mae_weeks": cv_mae_mean,
            **check,
        }
        pipelines[name] = pipe
        print(f"  {name:<26} MAE {mae} | R2 {r2} | GroupCV MAE {cv_mae_mean} | direction_ok={check['direction_ok']} {check['avg_change_weeks']}")

    # Choose: lowest holdout MAE among models whose what-if direction makes sense.
    ok_models = [n for n, r in results.items() if r["direction_ok"]]
    pool = ok_models if ok_models else list(results.keys())
    best_name = min(pool, key=lambda n: results[n]["holdout_2024_mae_weeks"])
    selection_note = (
        "Selected lowest-MAE model among those with sensible what-if direction."
        if ok_models
        else "WARNING: no model passed the direction check; picked lowest MAE. Treat simulator output with caution."
    )
    print(f"\nWinner: {best_name}. {selection_note}")

    # Feature importances (tree models only)
    top_drivers = {}
    reg = pipelines[best_name].named_steps["regressor"]
    if hasattr(reg, "feature_importances_"):
        ohe_names = list(
            pipelines[best_name].named_steps["preprocessor"]
            .named_transformers_["cat"].get_feature_names_out(CATEGORICAL_FEATURES)
        )
        names = NUMERIC_FEATURES + ohe_names
        top_drivers = dict(
            sorted(
                {n: round(float(i), 4) for n, i in zip(names, reg.feature_importances_)}.items(),
                key=lambda kv: kv[1], reverse=True,
            )[:8]
        )

    # Refit the winner on ALL data for deployment (metrics above stay honest)
    final_pipe = clone(pipelines[best_name]).fit(df[ALL_FEATURES], df[TARGET])
    joblib.dump(final_pipe, MODEL_FILE)

    summary = {
        "target": TARGET,
        "features_used": ALL_FEATURES,
        "validation": f"Train <= {TRAIN_END_YEAR}, test = {TEST_YEAR}; plus 5-fold GroupKFold by system_id",
        "selected_model": best_name,
        "selection_note": selection_note,
        "train_rows": len(train_df),
        "test_rows": len(test_df),
        "all_model_benchmarks": results,
        "winner_metrics": results[best_name],
        "top_drivers_importance": top_drivers,
    }
    with open(METRICS_FILE, "w") as f:
        json.dump(summary, f, indent=2)

    print(f"Saved model to {MODEL_FILE}\nSaved report to {METRICS_FILE}")


if __name__ == "__main__":
    train_and_compare_models()
