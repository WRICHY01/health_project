"""
Builds a per-system SCORECARD answering the two questions the Health track asks
that the Strain Index alone cannot:

  1. RECOVERY   - has this system bounced back from the pandemic shock?
  2. EFFICIENCY - does it get good patient outcomes for the resources it has?

Run after 02_rename_indices.py:   python 02b_scorecard.py
"""
import os
import json
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

from config import DATA_DIR, MASTER_CSV

SCORECARD_CSV = os.path.join(DATA_DIR, "system_scorecard.csv")
SCORECARD_JSON = os.path.join(DATA_DIR, "scorecard_summary.json")

RECENT_FROM_YEAR = 2023  # "current" performance window
RESOURCE_COLS = ["health_spend_per_capita_usd", "doctors_per_1000", "nurses_per_1000", "beds_per_1000"]


def minmax(s: pd.Series) -> pd.Series:
    return (s - s.min()) / (s.max() - s.min())


def recovery_table(df: pd.DataFrame) -> pd.DataFrame:
    """
    recovery_pct = how much of the pandemic damage has been undone.
        100% = back to (or better than) pre-pandemic strain
          0% = no better than the worst point of the pandemic
    """
    q = df.groupby(["system_id", "pandemic_phase", "year_quarter"])["strain_index"].mean().reset_index()

    baseline = q[q["pandemic_phase"] == "Pre-Pandemic"].groupby("system_id")["strain_index"].mean().rename("baseline_strain")
    peak = q[q["pandemic_phase"] == "Acute Pandemic"].groupby("system_id")["strain_index"].max().rename("peak_strain")

    latest_year = df["year"].max()
    current = (
        df[df["year"] == latest_year].groupby("system_id")["strain_index"].mean().rename("current_strain")
    )

    out = pd.concat([baseline, peak, current], axis=1).reset_index()
    damage = out["peak_strain"] - out["baseline_strain"]
    # If the pandemic never made a system worse than baseline, there is nothing to recover from
    out["recovery_pct"] = np.where(
        damage > 0.5,
        (out["peak_strain"] - out["current_strain"]) / damage * 100.0,
        100.0,
    )
    out["recovery_pct"] = out["recovery_pct"].clip(lower=0, upper=100).round(1)
    out["gap_to_baseline"] = (out["current_strain"] - out["baseline_strain"]).round(2)

    out["recovery_status"] = pd.cut(
        out["recovery_pct"],
        bins=[-0.1, 50, 90, 100.1],
        labels=["Still strained", "Recovering", "Recovered"],
    ).astype(str)
    return out.round(2)


def efficiency_table(df: pd.DataFrame) -> pd.DataFrame:
    """
    Patient-outcome score (higher = worse) vs what we would EXPECT given the
    resources (spend, doctors, nurses, beds). Systems that do better than
    expected for their resources are efficient; worse = resources not
    translating into outcomes (the SDG 12 'waste' story).
    """
    d = df[df["year"] >= RECENT_FROM_YEAR].copy()
    d["ed_breach_pct"] = 100.0 - d["ed_4hr_pct"]

    sysdf = (
        d.groupby(["system_id"])
        .agg(
            elective_wait_weeks=("elective_wait_weeks", "mean"),
            ed_breach_pct=("ed_breach_pct", "mean"),
            readmission_30d_pct=("readmission_30d_pct", "mean"),
            **{c: (c, "mean") for c in RESOURCE_COLS},
        )
        .reset_index()
    )

    outcome_cols = ["elective_wait_weeks", "ed_breach_pct", "readmission_30d_pct"]
    sysdf["outcome_score"] = sum(minmax(sysdf[c]) for c in outcome_cols) / len(outcome_cols) * 100.0

    # Expected outcome given resources, learned across all systems
    Xr = (sysdf[RESOURCE_COLS] - sysdf[RESOURCE_COLS].mean()) / sysdf[RESOURCE_COLS].std()
    reg = LinearRegression().fit(Xr, sysdf["outcome_score"])
    sysdf["expected_outcome"] = reg.predict(Xr)

    # Positive = better than expected for its resources
    sysdf["efficiency_residual"] = sysdf["expected_outcome"] - sysdf["outcome_score"]
    sysdf["efficiency_percentile"] = (sysdf["efficiency_residual"].rank(pct=True) * 100).round(1)

    sysdf["efficiency_label"] = pd.cut(
        sysdf["efficiency_percentile"],
        bins=[0, 25, 75, 100.1],
        labels=["Low efficiency", "As expected", "High efficiency"],
        include_lowest=True,
    ).astype(str)

    # Spending above the median but results in the bottom quarter = resources not paying off
    high_spend = sysdf["health_spend_per_capita_usd"] > sysdf["health_spend_per_capita_usd"].median()
    sysdf["high_spend_weak_results"] = high_spend & (sysdf["efficiency_label"] == "Low efficiency")

    keep = [
        "system_id", "outcome_score", "expected_outcome", "efficiency_percentile",
        "efficiency_label", "high_spend_weak_results", "health_spend_per_capita_usd",
    ]
    return sysdf[keep].rename(columns={"health_spend_per_capita_usd": "avg_spend_usd"}).round(2)


def main():
    df = pd.read_csv(MASTER_CSV)
    if "strain_index" not in df.columns:
        raise SystemExit("strain_index missing - run 02_rename_indices.py first.")

    meta = (
        df.sort_values("year_quarter")
        .groupby("system_id")
        .tail(1)[["system_id", "system_name", "country_name", "area_type", "income_group"]]
    )

    scorecard = (
        meta.merge(recovery_table(df), on="system_id", how="left")
        .merge(efficiency_table(df), on="system_id", how="left")
    )
    scorecard.to_csv(SCORECARD_CSV, index=False)

    summary = {
        "systems_scored": int(len(scorecard)),
        "recovery_status_counts": scorecard["recovery_status"].value_counts().to_dict(),
        "efficiency_label_counts": scorecard["efficiency_label"].value_counts().to_dict(),
        "high_spend_weak_results_count": int(scorecard["high_spend_weak_results"].sum()),
        "avg_recovery_pct": round(float(scorecard["recovery_pct"].mean()), 1),
        "least_recovered_5": scorecard.nsmallest(5, "recovery_pct")[
            ["system_id", "system_name", "country_name", "recovery_pct"]
        ].to_dict(orient="records"),
        "high_spend_weak_results_examples": scorecard[scorecard["high_spend_weak_results"]]
        .nsmallest(5, "efficiency_percentile")[
            ["system_id", "system_name", "country_name", "avg_spend_usd", "efficiency_percentile"]
        ].to_dict(orient="records"),
        "method_notes": {
            "recovery_pct": "100 = back to pre-pandemic strain; 0 = no better than the worst acute-pandemic quarter.",
            "efficiency": "Patient-outcome score (wait, ED breach, readmission) compared with what peers with similar spend, doctors, nurses and beds achieve.",
        },
    }
    with open(SCORECARD_JSON, "w") as f:
        json.dump(summary, f, indent=2)

    print(f"Saved scorecard -> {SCORECARD_CSV}  ({len(scorecard)} systems)")
    print("Recovery:", summary["recovery_status_counts"])
    print("Efficiency:", summary["efficiency_label_counts"])
    print("High spend but weak results:", summary["high_spend_weak_results_count"])


if __name__ == "__main__":
    main()