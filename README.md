# Healthcare Performance & Strain Intelligence System

An end-to-end data engineering, predictive modeling, and AI agent pipeline built to analyze regional healthcare performance, quantify operational strain, simulate resource interventions, and answer plain-English policy questions.

---

## Architecture Overview

```text
Raw Star Schema CSVs (5 tables)
       │
       ▼  [01_build_dataset.py]
Unified Master Dataset (5,936 region-quarter rows)
       │
       ▼  [02_rename_indices.py]
Normalized Composite Indices (0–100 Strain Index)
       │
       ▼  [03_train_model.py]
Random Forest Wait-Time Predictor & What-If Simulator
       │
       ▼  [04_api.py]
REST API Endpoints (FastAPI + JSON)
       │
       ▼  [05_agent.py]
Conversational AI Agent (LLM Tool-Calling)
```

---

## Project Structure

```text
health_project/
├── data/
│   ├── fact_health_performance.csv   # Core quarterly metrics (5,936 rows)
│   ├── country.csv                   # Country dimension (32 countries)
│   ├── health_system.csv             # Regional hospital network dimension (212 systems)
│   ├── date.csv                      # Quarterly & pandemic phase dimension (28 quarters)
│   ├── workforce.csv                 # Annual staffing survey data (1,484 rows)
│   └── DATA_DICTIONARY.md            # Column definitions and grain documentation
├── models/                           # Trained model artifacts (generated locally)
├── 01_build_dataset.py               # Star schema left joins & integrity checks
├── 02_rename_indices.py              # Min-max normalization & composite Strain Index
├── 03_train_model.py                 # Regression training, evaluation & what-if logic
├── 04_api.py                         # FastAPI service exposing metrics & predictions
├── 05_agent.py                       # Plain-English Q&A agent powered by function calling
└── README.md
```

---

## Pipeline Walkthrough

1. **Star Schema Integration (`01_build_dataset.py`)**
   * Joins the quarterly `fact_health_performance` table with `date`, `health_system`, `country`, and annual `workforce` records using `many_to_one` cardinality validation to preserve the exact **5,936 region-quarter grain** without row duplication.
2. **Composite Indices (`02_rename_indices.py`)**
   * Applies Min-Max normalization to standardize multi-unit clinical indicators (ICU occupancy %, elective wait times in weeks, staff burnout scores) onto a unified **0–100 Strain Index**.
3. **Predictive Modeling & What-If Simulation (`03_train_model.py`)**
   * Trains a `RandomForestRegressor` to predict elective waiting times from healthcare spending, bed capacity, and staffing ratios, enabling counterfactual simulations (e.g., *"How much do wait times drop if nurse density increases by 20%?"*).
4. **REST API Layer (`04_api.py`)**
   * Wraps data lookups, strain rankings, and model inference inside clean, documented **FastAPI** endpoints returning structured JSON.
5. **AI Analyst Agent (`05_agent.py`)**
   * Connects an LLM to the pipeline functions via structured tool-calling so non-technical users can ask natural-language questions (e.g., *"Which region in Nigeria recovered slowest?"*) and receive grounded, data-backed answers.

---

## Quickstart (Ubuntu / Linux)

### 1. Clone the repository & create a virtual environment
```bash
git clone https://github.com
cd health_project
python3 -m venv .hp_venv
source .hp_venv/bin/activate
```

### 2. Install dependencies
```bash
pip install pandas numpy scikit-learn joblib fastapi uvicorn
```
*(Add any LLM/agent packages used in `05_agent.py`, such as `google-genai`, `openai`, or `langgraph`.)*

### 3. Run the pipeline in sequence
```bash
# Step 1: Join raw CSVs into data/master_healthcare.csv
python 01_build_dataset.py

# Step 2: Compute normalized indices
python 02_rename_indices.py

# Step 3: Train and save the predictive model locally
python 03_train_model.py

# Step 4: Start the FastAPI server
uvicorn 04_api:app --reload

# Step 5: Run the conversational AI agent (in a separate terminal)
python 05_agent.py
```

Once the server is running, open `http://127.0.0` in your browser to test the interactive API endpoints.
