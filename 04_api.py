import os
import json
import joblib
import numpy as np
import pandas as pd
from typing import Optional
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field

DATA_DIR = "data"
MODELS_DIR = "models"

MASTER_CSV = os.path.join(DATA_DIR, "master_with_index.csv")
FINDINGS_JSON = os.path.join(DATA_DIR, "board_findings.json")
MODEL_FILE = os.path.join(MODELS_DIR, "wait_time_model.joblib")
METRICS_FILE = os.path.join(MODELS_DIR, "model_metrics.json")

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

app = FastAPI(
    title="Healthcare Operations & Capacity API",
    description="REST API serving star-schema health analytics, Strain Index rankings, and ML What-If simulations.",
    version="1.0.0",
)

# Load artifacts once at startup for fast millisecond responses
df = pd.read_csv(MASTER_CSV)
total_records = len(df)
pipeline = joblib.load(MODEL_FILE)

with open(FINDINGS_JSON, "r") as f:
    board_findings = json.load(f)

with open(METRICS_FILE, "r") as f:
    model_metrics = json.load(f)


class SimulationRequest(BaseModel):
    system_id: int = Field(..., description="Unique ID of the regional health system")
    nurses_pct_change: float = Field(0.0, ge=-50.0, le=100.0, description="Percentage change in nurses per 1,000")
    beds_pct_change: float = Field(0.0, ge=-50.0, le=100.0, description="Percentage change in beds per 1,000")
    vacancy_pct_point_change: float = Field(0.0, ge=-50.0, le=50.0, description="Percentage point shift in vacancy rate")


@app.get("/")
def health_check():
    return {
        "status": "online",
        "total_records": total_records,
        "countries_covered": int(df["country_name"].nunique()),
        "health_systems_covered": int(df["system_id"].nunique()),
    }


@app.get("/findings/{section}")
def get_board_findings(section: str):
    """
    Fetch precomputed board findings.
    Valid sections: 1_acute_care_shock, 2_elective_backlog, 3_health_spending,
    4_workforce_strain, 5_disease_trends, top_10_strained_systems, all
    """
    if section == "all":
        return board_findings
    if section not in board_findings:
        raise HTTPException(
            status_code=404,
            detail=f"Section '{section}' not found. Available: {list(board_findings.keys())}",
        )
    return board_findings[section]


@app.get("/strain/top")
def get_top_strained_regions(
    limit: int = Query(10, ge=1, le=50),
    country: Optional[str] = Query(None, description="Optional exact country name filter (e.g., United Kingdom)"),
    phase: Optional[str] = Query(None, description="Optional pandemic_phase filter (e.g., Acute Pandemic)"),
):
    """Returns regions ranked by highest average Strain Index (0-100)."""
    subset = df.copy()
    if country:
        subset = subset[subset["country_name"].str.lower() == country.lower()]
    if phase:
        subset = subset[subset["pandemic_phase"].str.lower() == phase.lower()]

    if subset.empty:
        raise HTTPException(status_code=404, detail="No records match the provided filters.")

    ranked = (
        subset.groupby(["system_id", "system_name", "country_name", "area_type"])
        .agg(
            avg_strain_index=("strain_index", "mean"),
            avg_icu_occupancy=("icu_occupancy_pct", "mean"),
            avg_elective_wait=("elective_wait_weeks", "mean"),
            avg_burnout=("burnout_index", "mean"),
        )
        .round(2)
        .sort_values("avg_strain_index", ascending=False)
        .head(limit)
        .reset_index()
    )
    return ranked.to_dict(orient="records")


@app.get("/regions/{system_id}")
def get_region_profile(system_id: int):
    """Returns quarterly performance and workforce trajectory for a single health system."""
    region_df = df[df["system_id"] == system_id].sort_values("year_quarter")
    if region_df.empty:
        raise HTTPException(status_code=404, detail=f"system_id {system_id} not found.")

    latest = region_df.iloc[-1]
    trajectory = region_df[
        [
            "year_quarter",
            "pandemic_phase",
            "strain_index",
            "icu_occupancy_pct",
            "ed_4hr_pct",
            "elective_wait_weeks",
            "burnout_index",
            "vacancy_rate_pct",
        ]
    ].to_dict(orient="records")

    return {
        "system_id": int(system_id),
        "system_name": latest["system_name"],
        "country_name": latest["country_name"],
        "area_type": latest["area_type"],
        "latest_quarter": latest["year_quarter"],
        "latest_strain_index": float(latest["strain_index"]),
        "quarterly_trajectory": trajectory,
    }


@app.get("/model/metrics")
def get_model_performance():
    """Returns ML model validation metrics (MAE, R²) and feature importances."""
    return model_metrics


@app.post("/simulate/what-if")
def run_what_if_simulation(req: SimulationRequest):
    """Simulates policy changes (nurses, beds, vacancies) on predicted elective wait times."""
    region_rows = df[df["system_id"] == req.system_id].sort_values("year_quarter")
    if region_rows.empty:
        raise HTTPException(status_code=404, detail=f"system_id {req.system_id} not found.")

    latest = region_rows.iloc[-1:].copy()
    baseline_pred = float(pipeline.predict(latest[NUMERIC_FEATURES + CATEGORICAL_FEATURES])[0])

    simulated = latest.copy()
    simulated["nurses_per_1000"] = simulated["nurses_per_1000"] * (1.0 + req.nurses_pct_change / 100.0)
    simulated["beds_per_1000"] = simulated["beds_per_1000"] * (1.0 + req.beds_pct_change / 100.0)
    simulated["vacancy_rate_pct"] = np.clip(
        simulated["vacancy_rate_pct"] + req.vacancy_pct_point_change, 0.0, 100.0
    )

    simulated_pred = float(pipeline.predict(simulated[NUMERIC_FEATURES + CATEGORICAL_FEATURES])[0])

    return {
        "system_id": req.system_id,
        "system_name": latest["system_name"].values[0],
        "country_name": latest["country_name"].values[0],
        "reference_quarter": latest["year_quarter"].values[0],
        "actual_wait_weeks": round(float(latest["elective_wait_weeks"].values[0]), 2),
        "baseline_predicted_weeks": round(baseline_pred, 2),
        "simulated_predicted_weeks": round(simulated_pred, 2),
        "projected_change_weeks": round(simulated_pred - baseline_pred, 2),
        "applied_levers": req.model_dump(),
    }
