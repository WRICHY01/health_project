"""Shared settings used by 03_train_model.py and 04_api.py.

burnout_index and icu_occupancy_pct are deliberately NOT model features.
They are consequences of staffing and capacity, so keeping them would freeze
them in the what-if simulator and hide the real effect of policy changes
(this is the "causal gap" fix).
"""
import os

DATA_DIR = "data"
MODELS_DIR = "models"

MASTER_CSV = os.path.join(DATA_DIR, "master_with_index.csv")
FINDINGS_JSON = os.path.join(DATA_DIR, "board_findings.json")
MODEL_FILE = os.path.join(MODELS_DIR, "wait_time_model.joblib")
METRICS_FILE = os.path.join(MODELS_DIR, "model_metrics.json")

# Levers a policymaker can actually pull + context variables
NUMERIC_FEATURES = [
    "beds_per_1000",
    "doctors_per_1000",
    "nurses_per_1000",
    "vacancy_rate_pct",
    "health_spend_per_capita_usd",
    "respiratory_illness_pct",
]

CATEGORICAL_FEATURES = [
    "pandemic_phase",
    "area_type",
    "income_group",
]

ALL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET = "elective_wait_weeks"

# Honest evaluation: train on the past, test on the final year
TRAIN_END_YEAR = 2023
TEST_YEAR = 2024