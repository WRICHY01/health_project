import os
import pandas as pd

DATA_DIR = "data"
OUTPUT_PATH = os.path.join(DATA_DIR, "master_healthcare.csv")

def build_master_dataset() -> pd.DataFrame:
    # 1. Load the 5 raw CSVs
    # Note: Check if your file is named 'fact_health_performance.csv' or 'health_performance.csv'
    perf_file = "fact_health_performance.csv" if os.path.exists(os.path.join(DATA_DIR, "fact_health_performance.csv")) else "health_performance.csv"
    
    fact = pd.read_csv(os.path.join(DATA_DIR, perf_file))
    workforce = pd.read_csv(os.path.join(DATA_DIR, "workforce.csv"))
    country = pd.read_csv(os.path.join(DATA_DIR, "country.csv"))
    system = pd.read_csv(os.path.join(DATA_DIR, "health_system.csv"))
    date = pd.read_csv(os.path.join(DATA_DIR, "date.csv"))

    print(f"Loaded raw rows -> fact: {len(fact)}, workforce: {len(workforce)}, country: {len(country)}, system: {len(system)}, date: {len(date)}")

    # 2. Drop duplicate foreign keys from dimension/secondary fact tables to avoid column collisions
    system_clean = system.drop(columns=["country_id"], errors="ignore")
    workforce_clean = workforce.drop(columns=["workforce_id", "country_id", "date_id"], errors="ignore")

    # 3. Execute Star Schema Left Joins with strict cardinality validation
    df = (
        fact
        .merge(date, on="date_id", how="left", validate="many_to_one")
        .merge(system_clean, on="system_id", how="left", validate="many_to_one")
        .merge(country, on="country_id", how="left", validate="many_to_one")
        .merge(
            workforce_clean,
            left_on=["system_id", "year"],
            right_on=["system_id", "survey_year"],
            how="left",
            validate="many_to_one"
        )
    )

    # 4. Integrity assertions
    assert len(df) == 5936, f"Row count mismatch! Expected 5936, got {len(df)}"
    
    null_counts = df.isnull().sum()
    nulls_present = null_counts[null_counts > 0]
    if not nulls_present.empty:
        print("\nWarning - Columns with missing values:")
        print(nulls_present)
    else:
        print("\nZero missing values across all joined columns.")

    # 5. Save master dataset for Checkpoints 2-5
    df.to_csv(OUTPUT_PATH, index=False)
    print(f"\nSuccess! Master dataset saved to {OUTPUT_PATH} with shape {df.shape}")
    print("\nColumns available:")
    print(list(df.columns))
    return df

if __name__ == "__main__":
    build_master_dataset()
