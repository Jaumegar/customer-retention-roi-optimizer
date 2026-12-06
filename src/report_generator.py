from pathlib import Path

import pandas as pd
import plotly.express as px


def generate_executive_report(
    plan_path: str | Path = "data/processed/customers_roi_plan.parquet",
    reports_dir: str | Path = "reports",
) -> None:
    """Export segment summary tables and interactive charts for stakeholder reporting."""
    out_dir = Path(reports_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(plan_path)
    targeted = df[df["targeted"] == 1].copy()

    # 1. Segment-level ROI breakdown
    segment_summary = (
        targeted.groupby(["contract_type", "tenure_segment"], as_index=False)
        .agg(
            targeted_customers=("customer_id", "count"),
            avg_churn_prob=("churn_prob", "mean"),
            avg_annualized_value=("annualized_value", "mean"),
            total_expected_saved_value=("expected_gross_save", "sum"),
            total_expected_net_profit=("expected_net_profit", "sum"),
        )
        .sort_values(by="total_expected_net_profit", ascending=False)
    )
    segment_summary = segment_summary.round(
        {
            "avg_churn_prob": 4,
            "avg_annualized_value": 2,
            "total_expected_saved_value": 2,
            "total_expected_net_profit": 2,
        }
    )
    segment_summary.to_csv(out_dir / "segment_roi_summary.csv", index=False)

    # 2. Top 20 priority retention targets
    top_targets = (
        targeted[
            [
                "customer_id",
                "contract_type",
                "tenure_segment",
                "monthly_charges",
                "annualized_value",
                "support_tickets",
                "churn_prob",
                "expected_net_profit",
            ]
        ]
        .head(20)
        .round({"churn_prob": 4, "expected_net_profit": 2})
    )
    top_targets.to_csv(out_dir / "top_20_targets.csv", index=False)

    # 3. Interactive Plotly chart: Expected Net Profit by Segment
    fig_segment = px.bar(
        segment_summary,
        x="tenure_segment",
        y="total_expected_net_profit",
        color="contract_type",
        barmode="group",
        title="Expected Net Profit ($) of Targeted Retention Offers by Segment",
        labels={
            "tenure_segment": "Customer Tenure Segment",
            "total_expected_net_profit": "Expected Net Profit ($)",
            "contract_type": "Contract Type",
        },
    )
    fig_segment.write_html(out_dir / "roi_by_segment.html")

    # 4. Interactive Plotly chart: Churn Risk vs. Annualized Value
    df["Targeting Status"] = df["targeted"].map(
        {1: "Targeted (Top ROI)", 0: "Not Targeted"}
    )
    fig_scatter = px.scatter(
        df,
        x="churn_prob",
        y="annualized_value",
        color="Targeting Status",
        opacity=0.65,
        title="Retention Targeting Frontier: Churn Probability vs. Annualized Customer Value",
        labels={
            "churn_prob": "Predicted Churn Probability",
            "annualized_value": "Annualized Value ($)",
        },
    )
    fig_scatter.write_html(out_dir / "targeting_frontier.html")

    print("Generated report artifacts in reports/:")
    print("  - reports/segment_roi_summary.csv")
    print("  - reports/top_20_targets.csv")
    print("  - reports/roi_by_segment.html")
    print("  - reports/targeting_frontier.html")


if __name__ == "__main__":
    generate_executive_report()
