# Customer Retention & ROI Optimization Pipeline

End-to-end data science and decision-optimization pipeline that predicts customer churn probability and allocates a fixed retention campaign budget to maximize expected net profit.

## 1. Business Objective
Rather than targeting all high-churn customers indiscriminately, this pipeline ranks customers by **Expected Net Profit**:

$$\text{Expected Net Profit}_i = (p_i \times s \times v_i) - c$$

where $p_i$ is predicted churn probability, $s$ is the assumed campaign save rate ($30\%$), $v_i$ is annualized customer value, and $c$ is the offer cost per customer ($\$15$).

## 2. Pipeline Architecture
1. **Data & Feature Engineering (`src/data_prep.py`):** Generates a 3,000-customer dataset and engineers tenure segments, historical revenue, annualized value, and high-support-friction indicators via **DuckDB SQL**.
2. **Churn Probability Modeling (`src/churn_model.py`):** Compares a **Calibrated Logistic Regression** baseline against a **LightGBM** classifier on a stratified 75/25 train/test split using ROC-AUC, Brier Score, and Log Loss.
3. **Budget-Constrained ROI Optimizer (`src/roi_optimizer.py`):** Filters for positive expected net profit ($> \$0$) and selects the highest-value targets up to a $\$5,000$ campaign budget.
4. **Executive Reporting (`src/report_generator.py`):** Exports segment-level ROI summaries and interactive HTML visualizations to `reports/`.

## 3. Model Validation Results (Test Set)

| Model | ROC-AUC | Brier Score | Log Loss |
| :--- | :---: | :---: | :---: |
| **Logistic Regression (Calibrated)** | **0.7291** | **0.1350** | **0.4282** |
| **LightGBM** | 0.6913 | 0.1452 | 0.4713 |

*Key finding:* On 3,000 tabular records, the calibrated linear model outperforms gradient boosting in both discrimination (ROC-AUC) and probability calibration (Brier Score / Log Loss), which directly governs expected-value accuracy.

## 4. Retention Campaign Simulation (`$5,000` Budget)
* **Customers Targeted:** 333 (out of 3,000)
* **Total Campaign Spend:** $\$4,995.00$ ($\$15.00$ per offer)
* **Expected Gross Saved Value:** $\$65,608.51$
* **Expected Net Gain:** $\$60,613.51$
* **Portfolio ROI:** $12.13\times$ ($1,213.5\%$)

## 5. How to Reproduce
```bash
python src/data_prep.py
python src/churn_model.py
python src/roi_optimizer.py
python src/report_generator.py