from pathlib import Path

import duckdb
import numpy as np
import pandas as pd


def generate_synthetic_churn_data(
    n_customers: int = 3000, seed: int = 42
) -> pd.DataFrame:
    """Create a realistic synthetic customer churn dataset for prototyping."""
    rng = np.random.default_rng(seed)

    tenure_months = rng.integers(1, 61, size=n_customers)
    contract_type = rng.choice(
        ["Month-to-month", "One year", "Two year"],
        size=n_customers,
        p=[0.55, 0.25, 0.20],
    )
    monthly_charges = np.round(rng.uniform(25.0, 120.0, size=n_customers), 2)
    support_tickets = rng.poisson(lam=1.2, size=n_customers)

    # Higher churn probability for short tenure, month-to-month contracts, and more tickets
    contract_penalty = np.where(
        contract_type == "Month-to-month",
        0.9,
        np.where(contract_type == "One year", 0.1, -0.5),
    )
    logit = (
        -1.6
        - 0.04 * tenure_months
        + contract_penalty
        + 0.012 * (monthly_charges - 60.0)
        + 0.35 * support_tickets
    )
    churn_prob = 1.0 / (1.0 + np.exp(-logit))
    churned = rng.binomial(1, churn_prob)

    return pd.DataFrame(
        {
            "customer_id": [f"CUST_{i:05d}" for i in range(1, n_customers + 1)],
            "tenure_months": tenure_months,
            "contract_type": contract_type,
            "monthly_charges": monthly_charges,
            "support_tickets": support_tickets,
            "churned": churned,
        }
    )


def load_raw_csv(csv_path: str | Path) -> pd.DataFrame:
    """Load raw customer churn data from a CSV file."""
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found at: {path}")
    return pd.read_csv(path)


def build_feature_table(df: pd.DataFrame) -> pd.DataFrame:
    """Engineer business and risk features from customer data using DuckDB."""
    con = duckdb.connect(database=":memory:")
    con.register("raw_customers", df)

    query = """
    SELECT
        *,
        CASE
            WHEN tenure_months <= 6 THEN '0-6m (High Risk Window)'
            WHEN tenure_months <= 24 THEN '7-24m (Growing)'
            ELSE '25m+ (Established)'
        END AS tenure_segment,
        ROUND(monthly_charges * tenure_months, 2) AS historical_revenue,
        ROUND(monthly_charges * 12, 2) AS annualized_value,
        CASE
            WHEN support_tickets >= 3 THEN 1
            ELSE 0
        END AS high_support_friction
    FROM raw_customers
    WHERE monthly_charges IS NOT NULL
      AND tenure_months IS NOT NULL
    """
    features_df = con.execute(query).df()
    con.close()
    return features_df


def save_processed_data(df: pd.DataFrame, output_path: str | Path) -> None:
    """Save the processed feature table to Parquet or CSV."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.suffix == ".parquet":
        df.to_parquet(out, index=False)
    else:
        df.to_csv(out, index=False)


if __name__ == "__main__":
    raw_df = generate_synthetic_churn_data()
    raw_path = Path("data/raw/synthetic_customers.csv")
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    raw_df.to_csv(raw_path, index=False)

    features_df = build_feature_table(raw_df)
    save_processed_data(features_df, "data/processed/customers_features.parquet")
    print(f"Saved {len(features_df)} rows to data/processed/customers_features.parquet")
