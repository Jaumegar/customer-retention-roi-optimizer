from pathlib import Path

import numpy as np
import pandas as pd


def load_scored_customers(
    path: str | Path = "data/processed/customers_scored.parquet",
) -> pd.DataFrame:
    """Load customer dataset with churn probabilities."""
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Scored data not found at: {file_path}")
    return pd.read_parquet(file_path)


def optimize_retention_budget(
    df: pd.DataFrame,
    budget: float = 5000.0,
    offer_cost: float = 15.0,
    save_rate: float = 0.30,
    value_col: str = "annualized_value",
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Select high-ROI retention targets under a fixed budget constraint."""
    opt_df = df.copy()
    opt_df["expected_gross_save"] = opt_df["churn_prob"] * save_rate * opt_df[value_col]
    opt_df["expected_net_profit"] = opt_df["expected_gross_save"] - offer_cost
    opt_df["expected_roi"] = np.where(
        offer_cost > 0, opt_df["expected_net_profit"] / offer_cost, 0.0
    )

    # Prioritize positive net-profit customers with highest expected net profit first
    candidates = (
        opt_df[opt_df["expected_net_profit"] > 0]
        .sort_values(by="expected_net_profit", ascending=False)
        .copy()
    )

    max_targets = int(budget // offer_cost)
    selected = candidates.head(max_targets).copy()
    selected["targeted"] = 1

    opt_df["targeted"] = 0
    opt_df.loc[selected.index, "targeted"] = 1

    total_cost = round(float(len(selected) * offer_cost), 2)
    expected_saved_value = round(float(selected["expected_gross_save"].sum()), 2)
    expected_net_gain = round(float(expected_saved_value - total_cost), 2)
    portfolio_roi = (
        round(float(expected_net_gain / total_cost), 4) if total_cost > 0 else 0.0
    )

    summary = {
        "budget": budget,
        "offer_cost": offer_cost,
        "save_rate": save_rate,
        "customers_targeted": int(len(selected)),
        "total_spend": total_cost,
        "expected_saved_value": expected_saved_value,
        "expected_net_gain": expected_net_gain,
        "portfolio_roi": portfolio_roi,
    }
    return opt_df, summary


if __name__ == "__main__":
    scored_df = load_scored_customers()
    optimized_df, roi_summary = optimize_retention_budget(scored_df)

    out_path = Path("data/processed/customers_roi_plan.parquet")
    optimized_df.to_parquet(out_path, index=False)

    print("Retention ROI Optimization Summary:")
    for key, val in roi_summary.items():
        print(f"  {key}: {val}")
    print(f"Saved retention plan to {out_path}")
