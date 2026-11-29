import os
import json
import importlib
import joblib
import numpy as np
import pandas as pd
from typing import Optional
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from config import (
    DATA_DIR, MASTER_CSV, FINDINGS_JSON, MODEL_FILE, METRICS_FILE, ALL_FEATURES,
)

SCORECARD_CSV = os.path.join(DATA_DIR, "system_scorecard.csv")
SCORECARD_JSON = os.path.join(DATA_DIR, "scorecard_summary.json")

app = FastAPI(
    title="Healthcare Operations & Capacity API",
    description="REST API serving star-schema health analytics, Strain Index rankings, and ML What-If simulations.",
    version="1.1.0",
)

# FIX 4a: CORS so the Next.js frontend (localhost:3000) can call this API.
# I'll tighten "*" to the deployed frontend URL in future changes.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load artifacts once at startup
df = pd.read_csv(MASTER_CSV)
total_records = len(df)
pipeline = joblib.load(MODEL_FILE)

with open(FINDINGS_JSON, "r") as f:
    board_findings = json.load(f)

with open(METRICS_FILE, "r") as f:
    model_metrics = json.load(f)


# Scorecard (recovery + efficiency). Created by 02b_scorecard.py
scorecard = pd.read_csv(SCORECARD_CSV) if os.path.exists(SCORECARD_CSV) else None
scorecard_summary = None
if os.path.exists(SCORECARD_JSON):
    with open(SCORECARD_JSON, "r") as f:
        scorecard_summary = json.load(f)


class SimulationRequest(BaseModel):
    system_id: int = Field(..., description="Unique ID of the regional health system")
    nurses_pct_change: float = Field(0.0, ge=-50.0, le=100.0, description="Percentage change in nurses per 1,000")
    beds_pct_change: float = Field(0.0, ge=-50.0, le=100.0, description="Percentage change in beds per 1,000")
    vacancy_pct_point_change: float = Field(0.0, ge=-50.0, le=50.0, description="Percentage point shift in vacancy rate")


class AskRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=1000)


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
    """Valid sections: 1_acute_care_shock, 2_elective_backlog, 3_health_spending,
    4_workforce_strain, 5_disease_trends, top_10_strained_systems, all"""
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
    country: Optional[str] = Query(None, description="Optional exact country name filter"),
    phase: Optional[str] = Query(None, description="Optional pandemic_phase filter"),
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
    """Quarterly performance and workforce trajectory for a single health system."""
    region_df = df[df["system_id"] == system_id].sort_values("year_quarter")
    if region_df.empty:
        raise HTTPException(status_code=404, detail=f"system_id {system_id} not found.")

    latest = region_df.iloc[-1]
    trajectory = region_df[
        [
            "year_quarter", "pandemic_phase", "strain_index", "icu_occupancy_pct",
            "ed_4hr_pct", "elective_wait_weeks", "burnout_index", "vacancy_rate_pct",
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
    """ML validation metrics (time-based holdout + grouped CV) and feature importances."""
    return model_metrics


@app.post("/simulate/what-if")
def run_what_if_simulation(req: SimulationRequest):
    """Simulates policy changes (nurses, beds, vacancies) on predicted elective wait times."""
    region_rows = df[df["system_id"] == req.system_id].sort_values("year_quarter")
    if region_rows.empty:
        raise HTTPException(status_code=404, detail=f"system_id {req.system_id} not found.")

    latest = region_rows.iloc[-1:].copy()
    baseline_pred = float(pipeline.predict(latest[ALL_FEATURES])[0])

    simulated = latest.copy()
    simulated["nurses_per_1000"] = simulated["nurses_per_1000"] * (1.0 + req.nurses_pct_change / 100.0)
    simulated["beds_per_1000"] = simulated["beds_per_1000"] * (1.0 + req.beds_pct_change / 100.0)
    simulated["vacancy_rate_pct"] = np.clip(
        simulated["vacancy_rate_pct"] + req.vacancy_pct_point_change, 0.0, 100.0
    )
    simulated_pred = float(pipeline.predict(simulated[ALL_FEATURES])[0])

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
        "model_used": model_metrics.get("selected_model"),
        # FIX 2: honest wording about what the number means
        "note": (
            "Predicted association from historical patterns, holding other factors constant. "
            "It is not a guaranteed causal effect."
        ),
    }



# ---- Recovery + efficiency scorecard ----
def _require_scorecard():
    if scorecard is None:
        raise HTTPException(status_code=503, detail="Scorecard not built. Run 02b_scorecard.py and restart the API.")


@app.get("/scorecard/summary")
def get_scorecard_summary():
    """Headline counts: how many systems recovered, how many are efficient, how many spend a lot for weak results."""
    _require_scorecard()
    return scorecard_summary


@app.get("/scorecard")
def get_scorecard(
    country: Optional[str] = Query(None, description="Exact country name"),
    recovery_status: Optional[str] = Query(None, description="Recovered | Recovering | Still strained"),
    efficiency_label: Optional[str] = Query(None, description="High efficiency | As expected | Low efficiency"),
    high_spend_weak_results: Optional[bool] = Query(None, description="true = only systems spending above median with weak results"),
    limit: int = Query(20, ge=1, le=300),
):
    """Filterable list of systems with recovery and efficiency scores."""
    _require_scorecard()
    sub = scorecard.copy()
    if country:
        sub = sub[sub["country_name"].str.lower() == country.lower()]
    if recovery_status:
        sub = sub[sub["recovery_status"].str.lower() == recovery_status.lower()]
    if efficiency_label:
        sub = sub[sub["efficiency_label"].str.lower() == efficiency_label.lower()]
    if high_spend_weak_results is not None:
        sub = sub[sub["high_spend_weak_results"] == high_spend_weak_results]
    if sub.empty:
        raise HTTPException(status_code=404, detail="No systems match the provided filters.")
    sub = sub.sort_values("recovery_pct").head(limit)
    return json.loads(sub.to_json(orient="records"))


@app.get("/scorecard/{system_id}")
def get_system_scorecard(system_id: int):
    _require_scorecard()
    row = scorecard[scorecard["system_id"] == system_id]
    if row.empty:
        raise HTTPException(status_code=404, detail=f"system_id {system_id} not found.")
    return json.loads(row.to_json(orient="records"))[0]

# ---- FIX 4b: chat endpoint wrapping the LangGraph agent ----
_agent = None
_agent_module = None


def _get_agent():
    """Lazy-load so the API still starts if GEMINI_API_KEY is missing."""
    global _agent, _agent_module
    if _agent is None:
        _agent_module = importlib.import_module("05_agent")  # file name starts with a digit
        _agent = _agent_module.build_agent()
    return _agent, _agent_module


@app.post("/ask")
def ask_agent(req: AskRequest):
    """Natural-language question -> agent calls the tools above -> text answer."""
    try:
        agent, module = _get_agent()
        answer = module.answer_question(agent, req.question)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Agent error: {e}")
    return {"question": req.question, "answer": answer}



# import json
# import importlib
# import joblib
# import numpy as np
# import pandas as pd
# from typing import Optional
# from fastapi import FastAPI, HTTPException, Query
# from fastapi.middleware.cors import CORSMiddleware
# from pydantic import BaseModel, Field

# from config import (
#     MASTER_CSV, FINDINGS_JSON, MODEL_FILE, METRICS_FILE, ALL_FEATURES,
# )

# app = FastAPI(
#     title="Healthcare Operations & Capacity API",
#     description="REST API serving star-schema health analytics, Strain Index rankings, and ML What-If simulations.",
#     version="1.1.0",
# )

# # CORS so the Next.js frontend (localhost:3000) can call this API.
# # I'll tighten "*" to the deployed frontend URL in future changes.
# app.add_middleware(
#     CORSMiddleware,
#     allow_origins=["*"],
#     allow_credentials=False,
#     allow_methods=["*"],
#     allow_headers=["*"],
# )

# # Load artifacts once at startup
# df = pd.read_csv(MASTER_CSV)
# total_records = len(df)
# pipeline = joblib.load(MODEL_FILE)

# with open(FINDINGS_JSON, "r") as f:
#     board_findings = json.load(f)

# with open(METRICS_FILE, "r") as f:
#     model_metrics = json.load(f)


# class SimulationRequest(BaseModel):
#     system_id: int = Field(..., description="Unique ID of the regional health system")
#     nurses_pct_change: float = Field(0.0, ge=-50.0, le=100.0, description="Percentage change in nurses per 1,000")
#     beds_pct_change: float = Field(0.0, ge=-50.0, le=100.0, description="Percentage change in beds per 1,000")
#     vacancy_pct_point_change: float = Field(0.0, ge=-50.0, le=50.0, description="Percentage point shift in vacancy rate")


# class AskRequest(BaseModel):
#     question: str = Field(..., min_length=3, max_length=1000)


# @app.get("/")
# def health_check():
#     return {
#         "status": "online",
#         "total_records": total_records,
#         "countries_covered": int(df["country_name"].nunique()),
#         "health_systems_covered": int(df["system_id"].nunique()),
#     }


# @app.get("/findings/{section}")
# def get_board_findings(section: str):
#     """Valid sections: 1_acute_care_shock, 2_elective_backlog, 3_health_spending,
#     4_workforce_strain, 5_disease_trends, top_10_strained_systems, all"""
#     if section == "all":
#         return board_findings
#     if section not in board_findings:
#         raise HTTPException(
#             status_code=404,
#             detail=f"Section '{section}' not found. Available: {list(board_findings.keys())}",
#         )
#     return board_findings[section]


# @app.get("/strain/top")
# def get_top_strained_regions(
#     limit: int = Query(10, ge=1, le=50),
#     country: Optional[str] = Query(None, description="Optional exact country name filter"),
#     phase: Optional[str] = Query(None, description="Optional pandemic_phase filter"),
# ):
#     """Returns regions ranked by highest average Strain Index (0-100)."""
#     subset = df.copy()
#     if country:
#         subset = subset[subset["country_name"].str.lower() == country.lower()]
#     if phase:
#         subset = subset[subset["pandemic_phase"].str.lower() == phase.lower()]

#     if subset.empty:
#         raise HTTPException(status_code=404, detail="No records match the provided filters.")

#     ranked = (
#         subset.groupby(["system_id", "system_name", "country_name", "area_type"])
#         .agg(
#             avg_strain_index=("strain_index", "mean"),
#             avg_icu_occupancy=("icu_occupancy_pct", "mean"),
#             avg_elective_wait=("elective_wait_weeks", "mean"),
#             avg_burnout=("burnout_index", "mean"),
#         )
#         .round(2)
#         .sort_values("avg_strain_index", ascending=False)
#         .head(limit)
#         .reset_index()
#     )
#     return ranked.to_dict(orient="records")


# @app.get("/regions/{system_id}")
# def get_region_profile(system_id: int):
#     """Quarterly performance and workforce trajectory for a single health system."""
#     region_df = df[df["system_id"] == system_id].sort_values("year_quarter")
#     if region_df.empty:
#         raise HTTPException(status_code=404, detail=f"system_id {system_id} not found.")

#     latest = region_df.iloc[-1]
#     trajectory = region_df[
#         [
#             "year_quarter", "pandemic_phase", "strain_index", "icu_occupancy_pct",
#             "ed_4hr_pct", "elective_wait_weeks", "burnout_index", "vacancy_rate_pct",
#         ]
#     ].to_dict(orient="records")

#     return {
#         "system_id": int(system_id),
#         "system_name": latest["system_name"],
#         "country_name": latest["country_name"],
#         "area_type": latest["area_type"],
#         "latest_quarter": latest["year_quarter"],
#         "latest_strain_index": float(latest["strain_index"]),
#         "quarterly_trajectory": trajectory,
#     }


# @app.get("/model/metrics")
# def get_model_performance():
#     """ML validation metrics (time-based holdout + grouped CV) and feature importances."""
#     return model_metrics


# @app.post("/simulate/what-if")
# def run_what_if_simulation(req: SimulationRequest):
#     """Simulates policy changes (nurses, beds, vacancies) on predicted elective wait times."""
#     region_rows = df[df["system_id"] == req.system_id].sort_values("year_quarter")
#     if region_rows.empty:
#         raise HTTPException(status_code=404, detail=f"system_id {req.system_id} not found.")

#     latest = region_rows.iloc[-1:].copy()
#     baseline_pred = float(pipeline.predict(latest[ALL_FEATURES])[0])

#     simulated = latest.copy()
#     simulated["nurses_per_1000"] = simulated["nurses_per_1000"] * (1.0 + req.nurses_pct_change / 100.0)
#     simulated["beds_per_1000"] = simulated["beds_per_1000"] * (1.0 + req.beds_pct_change / 100.0)
#     simulated["vacancy_rate_pct"] = np.clip(
#         simulated["vacancy_rate_pct"] + req.vacancy_pct_point_change, 0.0, 100.0
#     )
#     simulated_pred = float(pipeline.predict(simulated[ALL_FEATURES])[0])

#     return {
#         "system_id": req.system_id,
#         "system_name": latest["system_name"].values[0],
#         "country_name": latest["country_name"].values[0],
#         "reference_quarter": latest["year_quarter"].values[0],
#         "actual_wait_weeks": round(float(latest["elective_wait_weeks"].values[0]), 2),
#         "baseline_predicted_weeks": round(baseline_pred, 2),
#         "simulated_predicted_weeks": round(simulated_pred, 2),
#         "projected_change_weeks": round(simulated_pred - baseline_pred, 2),
#         "applied_levers": req.model_dump(),
#         "model_used": model_metrics.get("selected_model"),
#         "note": (
#             "Predicted association from historical patterns, holding other factors constant. "
#             "It is not a guaranteed causal effect."
#         ),
#     }


# _agent = None
# _agent_module = None


# def _get_agent():
#     """Lazy-load so the API still starts if GEMINI_API_KEY is missing."""
#     global _agent, _agent_module
#     if _agent is None:
#         _agent_module = importlib.import_module("05_agent")
#         _agent = _agent_module.build_agent()
#     return _agent, _agent_module


# @app.post("/ask")
# def ask_agent(req: AskRequest):
#     """Natural-language question -> agent calls the tools above -> text answer."""
#     try:
#         agent, module = _get_agent()
#         answer = module.answer_question(agent, req.question)
#     except Exception as e:
#         raise HTTPException(status_code=500, detail=f"Agent error: {e}")
#     return {"question": req.question, "answer": answer}