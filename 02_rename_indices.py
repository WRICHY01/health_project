import os
import json
import pandas as pd
import numpy as np

DATA_DIR = "data"
INPUT_PATH = os.path.join(DATA_DIR, "master_healthcare.csv")
OUTPUT_DATA_PATH = os.path.join(DATA_DIR, "master_with_index.csv")
SUMMARY_JSON_PATH = os.path.join(DATA_DIR, "board_findings.json")


def compute_strain_index(df: pd.DataFrame) -> pd.DataFrame:
    """
    Computes a composite 0-100 Strain Index across 5 operational & workforce stress metrics.
    Higher score = higher systemic strain.
    Note: ed_4hr_pct is inverted (100 - ed_4hr_pct) because lower 4-hour compliance means higher strain.
    """
    df = df.copy()
    df["ed_breach_pct"] = 100.0 - df["ed_4hr_pct"]

    strain_components = [
        "icu_occupancy_pct",
        "elective_wait_weeks",
        "ed_breach_pct",
        "vacancy_rate_pct",
        "burnout_index",
    ]

    norm_cols = []
    for col in strain_components:
        col_min = df[col].min()
        col_max = df[col].max()
        norm_col = f"{col}_norm"
        df[norm_col] = (df[col] - col_min) / (col_max - col_min)
        norm_cols.append(norm_col)

    df["strain_index"] = (df[norm_cols].mean(axis=1) * 100).round(2)
    return df


def run_board_analyses(df: pd.DataFrame) -> dict:
    findings = {}

    # 1. ACUTE CARE SHOCK
    icu_by_phase = df.groupby("pandemic_phase")["icu_occupancy_pct"].mean().round(2).to_dict()
    
    # Country-level ICU jump: Pre-Pandemic vs Acute Pandemic
    icu_country = (
        df[df["pandemic_phase"].isin(["Pre-Pandemic", "Acute Pandemic"])]
        .pivot_table(index="country_name", columns="pandemic_phase", values="icu_occupancy_pct", aggfunc="mean")
    )
    icu_country["icu_jump_pct_pts"] = (icu_country["Acute Pandemic"] - icu_country["Pre-Pandemic"]).round(2)
    top_icu_jump = icu_country.sort_values("icu_jump_pct_pts", ascending=False).head(5)["icu_jump_pct_pts"].to_dict()

    # Lowest ED 4-hour performance quarter
    ed_quarterly = df.groupby("year_quarter")["ed_4hr_pct"].mean().round(2)
    worst_ed_quarter = ed_quarterly.idxmin()
    worst_ed_value = float(ed_quarterly.min())

    # Respiratory illness across phases
    resp_by_phase = df.groupby("pandemic_phase")["respiratory_illness_pct"].mean().round(2).to_dict()

    findings["1_acute_care_shock"] = {
        "icu_occupancy_by_phase": icu_by_phase,
        "top_5_countries_icu_jump": top_icu_jump,
        "worst_ed_4hr_quarter": {"quarter": worst_ed_quarter, "ed_4hr_pct": worst_ed_value},
        "respiratory_illness_by_phase": resp_by_phase,
    }

    # 2. ELECTIVE BACKLOG & RECOVERY
    elective_19_21 = (
        df[df["year"].isin([2019, 2021])]
        .pivot_table(index="country_name", columns="year", values="elective_wait_weeks", aggfunc="mean")
    )
    elective_19_21["change_weeks"] = (elective_19_21[2021] - elective_19_21[2019]).round(2)
    overall_elective_2019 = round(float(elective_19_21[2019].mean()), 2)
    overall_elective_2021 = round(float(elective_19_21[2021].mean()), 2)

    # Nordic + Germany post-2021 quarterly trajectory
    target_countries = ["Sweden", "Norway", "Denmark", "Finland", "Germany"]
    nordic_de_post21 = (
        df[(df["country_name"].isin(target_countries)) & (df["year"] >= 2021)]
        .pivot_table(index="year_quarter", columns="country_name", values="elective_wait_weeks", aggfunc="mean")
        .round(2)
        .to_dict()
    )

    # UK vs EU member countries year by year
    uk_elective = df[df["country_name"] == "United Kingdom"].groupby("year")["elective_wait_weeks"].mean().round(2).to_dict()
    eu_elective = df[df["is_eu_member"] == True].groupby("year")["elective_wait_weeks"].mean().round(2).to_dict()

    findings["2_elective_backlog"] = {
        "overall_mean_wait_2019_vs_2021": {"2019": overall_elective_2019, "2021": overall_elective_2021},
        "country_change_summary": {
            "median_change_weeks": round(float(elective_19_21["change_weeks"].median()), 2),
            "min_change_weeks": round(float(elective_19_21["change_weeks"].min()), 2),
            "max_change_weeks": round(float(elective_19_21["change_weeks"].max()), 2),
        },
        "uk_vs_eu_elective_wait_yearly": {"UK": uk_elective, "EU_Members": eu_elective},
        "nordic_germany_post2021_available": list(nordic_de_post21.keys()),
    }

    # 3. HEALTH SPENDING (UK vs EU)
    uk_spend_overall = round(float(df[df["country_name"] == "United Kingdom"]["health_spend_per_capita_usd"].mean()), 2)
    eu_spend_overall = round(float(df[df["is_eu_member"] == True]["health_spend_per_capita_usd"].mean()), 2)
    uk_spend_yearly = df[df["country_name"] == "United Kingdom"].groupby("year")["health_spend_per_capita_usd"].mean().round(2).to_dict()
    eu_spend_yearly = df[df["is_eu_member"] == True].groupby("year")["health_spend_per_capita_usd"].mean().round(2).to_dict()

    findings["3_health_spending"] = {
        "overall_mean_usd": {"UK": uk_spend_overall, "EU_Members": eu_spend_overall},
        "yearly_mean_usd": {"UK": uk_spend_yearly, "EU_Members": eu_spend_yearly},
    }

    # 4. WORKFORCE UNDER STRAIN (Deduplicate to annual region-year grain to avoid 4x weighting)
    wf_annual = df.drop_duplicates(subset=["system_id", "year"])
    burnout_yearly = wf_annual.groupby("year")["burnout_index"].mean().round(2)
    peak_burnout_year = int(burnout_yearly.idxmax())
    peak_burnout_val = float(burnout_yearly.max())

    vacancy_burnout_corr = round(float(wf_annual["vacancy_rate_pct"].corr(wf_annual["burnout_index"])), 4)

    uk_vacancy = wf_annual[wf_annual["country_name"] == "United Kingdom"].groupby("year")["vacancy_rate_pct"].mean().round(2).to_dict()
    eu_vacancy = wf_annual[wf_annual["is_eu_member"] == True].groupby("year")["vacancy_rate_pct"].mean().round(2).to_dict()

    # Post-2022 burnout change: UK vs Other High-Income Countries
    hic_other = wf_annual[(wf_annual["income_group"] == "High income") & (wf_annual["country_name"] != "United Kingdom")]
    uk_burnout_post22 = wf_annual[wf_annual["country_name"] == "United Kingdom"].groupby("year")["burnout_index"].mean().round(2).to_dict()
    hic_burnout_post22 = hic_other.groupby("year")["burnout_index"].mean().round(2).to_dict()

    findings["4_workforce_strain"] = {
        "burnout_by_year": burnout_yearly.to_dict(),
        "peak_burnout": {"year": peak_burnout_year, "score": peak_burnout_val},
        "vacancy_vs_burnout_pearson_r": vacancy_burnout_corr,
        "uk_vs_eu_vacancy_rate": {"UK": uk_vacancy, "EU_Members": eu_vacancy},
        "uk_vs_other_high_income_burnout": {"UK": uk_burnout_post22, "Other_High_Income": hic_burnout_post22},
    }

    # 5. LONG-RUNNING DISEASE TRENDS
    cvd_who = df.groupby(["who_region", "year"])["cardiovascular_prevalence_pct"].mean().unstack().round(2).to_dict()
    diabetes_who = df.groupby(["who_region", "year"])["diabetes_prevalence_pct"].mean().unstack().round(2).to_dict()
    cancer_income = df.groupby(["income_group", "year"])["cancer_incidence_per_100k"].mean().unstack().round(2).to_dict()

    findings["5_disease_trends"] = {
        "cardiovascular_by_who_region_yearly": cvd_who,
        "diabetes_by_who_region_yearly": diabetes_who,
        "cancer_incidence_by_income_group_yearly": cancer_income,
    }

    # Top 10 Most Strained Regions Overall
    top_strained = (
        df.groupby(["country_name", "system_name"])["strain_index"]
        .mean()
        .round(2)
        .sort_values(ascending=False)
        .head(10)
        .reset_index()
        .to_dict(orient="records")
    )
    findings["top_10_strained_systems"] = top_strained

    return findings


def main():
    df = pd.read_csv(INPUT_PATH)
    df_indexed = compute_strain_index(df)
    df_indexed.to_csv(OUTPUT_DATA_PATH, index=False)

    findings = run_board_analyses(df_indexed)
    with open(SUMMARY_JSON_PATH, "w") as f:
        json.dump(findings, f, indent=2)

    print(f"Saved enriched dataset with Strain Index to: {OUTPUT_DATA_PATH}")
    print(f"Saved exact analytical findings to: {SUMMARY_JSON_PATH}\n")
    print("=== QUICK HEADLINE PREVIEW ===")
    print("1. ICU Occupancy by Phase:", findings["1_acute_care_shock"]["icu_occupancy_by_phase"])
    print("2. Worst ED 4-Hr Quarter:", findings["1_acute_care_shock"]["worst_ed_4hr_quarter"])
    print("3. Elective Wait 2019 vs 2021:", findings["2_elective_backlog"]["overall_mean_wait_2019_vs_2021"])
    print("4. Overall Spend (UK vs EU):", findings["3_health_spending"]["overall_mean_usd"])
    print("5. Peak Burnout & Vacancy Correlation:", findings["4_workforce_strain"]["peak_burnout"], "r =", findings["4_workforce_strain"]["vacancy_vs_burnout_pearson_r"])
    print("6. Top 3 Most Strained Regions:", findings["top_10_strained_systems"][:3])


if __name__ == "__main__":
    main()
