
import sys
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


# 1. Load raw data
def load_raw(path):
    return pd.read_csv(
        path,
        dtype=str,
        keep_default_na=False
    )


# 2. Clean customer data
def clean_customers(raw):

    # Work on a copy; don't modify the original DataFrame
    df = raw.copy()

    # R1: Remove leading and trailing spaces
    for col in df.columns:
        df[col] = df[col].str.strip()

    # R2: Convert plan and area_type to Title Case
    df["plan"] = df["plan"].str.title()
    df["area_type"] = df["area_type"].str.title()

    # R3: Convert monthly_fee to integer
    df["monthly_fee"] = (
        df["monthly_fee"]
        .str.replace("Rs", "", regex=False)
        .str.replace(",", "", regex=False)
        .str.strip()
    )
    df["monthly_fee"] = pd.to_numeric(
        df["monthly_fee"], errors="coerce"
    )

    # R4: Convert churned to 1 or 0; remove invalid values
    df["churned"] = df["churned"].str.lower()
    df = df[df["churned"].isin(["yes", "no"])].copy()
    df["churned"] = df["churned"].map({
        "yes": 1,
        "no": 0
    })

    # R5: Remove duplicate customer IDs, keeping first
    df = df.drop_duplicates(
        subset="customer_id",
        keep="first"
    )

    # R6: Keep valid tenure values >= 1
    df["tenure_months"] = pd.to_numeric(
        df["tenure_months"], errors="coerce"
    )
    df = df[
        df["tenure_months"].notna() &
        (df["tenure_months"] >= 1)
    ].copy()

    # R7: Convert average speed to numeric; keep missing values
    df["avg_speed_mbps"] = pd.to_numeric(
        df["avg_speed_mbps"], errors="coerce"
    )

    # R8: Convert count columns to integers
    count_columns = [
        "outages_last_3m",
        "support_calls_last_3m",
        "late_payments_last_6m"
    ]

    for col in count_columns:
        df[col] = pd.to_numeric(
            df[col], errors="coerce"
        ).astype(int)

    # Convert whole-number columns to integer
    df["monthly_fee"] = df["monthly_fee"].astype(int)
    df["tenure_months"] = df["tenure_months"].astype(int)

    # Preserve original column order and reset index
    return df[raw.columns].reset_index(drop=True)


# 3. Calculate churn percentage by category
def churn_rate_by(df, column):

    result = (
        df.groupby(column)["churned"]
        .mean()
        .mul(100)
        .round(1)
        .sort_index()
    )

    return result


# 4. Main function
def main(argv=None):

    if argv is None:
        argv = sys.argv[1:]

    path = argv[0] if argv else "data/customers.csv"

    raw = load_raw(path)
    clean = clean_customers(raw)

    churn_rate = clean["churned"].mean() * 100
    missing_speed = clean["avg_speed_mbps"].isna().sum()

    print(f"Raw rows: {len(raw)}")
    print(f"Clean rows: {len(clean)}")
    print(f"Churn rate: {churn_rate:.1f}%")
    print(f"Missing avg_speed_mbps: {missing_speed}")

    # Create output directory
    out_dir = Path("out")
    out_dir.mkdir(exist_ok=True)

    # Save cleaned dataset
    clean.to_csv(out_dir / "customers_clean.csv", index=False)

    # Create two EDA charts
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    churn_rate_by(clean, "payment_mode").plot(
        kind="bar",
        ax=axes[0],
        title="Churn Rate by Payment Mode"
    )
    axes[0].set_ylabel("Churn Rate (%)")
    axes[0].set_xlabel("Payment Mode")

    churn_rate_by(clean, "support_calls_last_3m").plot(
        kind="bar",
        ax=axes[1],
        title="Churn Rate by Support Calls"
    )
    axes[1].set_ylabel("Churn Rate (%)")
    axes[1].set_xlabel("Support Calls")

    plt.tight_layout()
    plt.savefig(out_dir / "eda.png")
    plt.close()

    return 0


if __name__ == "__main__":
    sys.exit(main())
