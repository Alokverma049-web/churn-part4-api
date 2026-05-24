# Churn API Production Monitoring & Responsible Use Plan

This monitoring plan details the strategies, metrics, and thresholds required to maintain, monitor, and ethically utilize the **60-Day Churn Classifier API** in production. 

---

## 1. Production Monitoring Strategy

To ensure that the Gradient Boosting Classifier continues to deliver reliable predictions and high business value, we will track four core dimensions: data drift, prediction drift, business metrics, and operational performance.

### A. Data Drift (Input Quality)
*   **What to track:** Weekly distributions of the 25 input features sent by the CRM system to the `/predict` endpoint.
*   **Key signals:** Significant shifts in customer behavior (e.g., rising inactivity, support surges).
*   **Alert threshold:** If the mean of `recency_days` shifts by **>15%** or if web activity `sessions_30d` drops by **>20%** compared to the baseline validation data, trigger an automatic warning. This indicates either a pipeline logging failure or a major macro-environmental change (e.g., season-end, site bug).
*   **Tooling:** Use custom Kolmogorov-Smirnov (KS) tests or integrate lightweight drift tracking libraries (such as Evidently AI or Great Expectations) on weekly prediction logs.

### B. Prediction Drift (Output Quality)
*   **What to track:** Daily and weekly rolling percentages of customers classified as `medium` or `high` risk (i.e., those with `churn_probability >= 0.5477`).
*   **Baseline:** The holdout test set scored **47.6%** churners.
*   **Alert threshold:** If the proportion of customers flagged for proactive CRM outreach shifts outside **35% - 60%** for three consecutive days, alert the data science team. A sudden spike might imply data pipeline corruption or a bad upstream merge.

### C. Business Metric Validation (60-Day Lagged Feedback)
*   **What to track:** Join daily API prediction records against actual purchase behavior exactly 60 days post-prediction.
*   **Metrics:** Re-evaluate ROC-AUC, PR-AUC, Precision, and Recall on live cohorts.
*   **Alert threshold:** 
    *   Baseline test set achieved a **PR-AUC of 0.8306** and **Recall of 77.98%** at the optimal operating threshold of **0.5477**.
    *   If live cohort **PR-AUC drops below 0.75** or if **Recall drops below 70.0%** for two consecutive cohorts, trigger an immediate model audit.

### D. Operational Performance
*   **What to track:** HTTP status codes and response latencies.
*   **Alert thresholds:**
    *   **p95 Latency:** Alert if latency exceeds **200ms** (target performance is <50ms per single `/predict` call).
    *   **HTTP 422 Errors:** Alert if validation failures rise above **2.0%** of total requests (indicates the CRM team is sending malformed demographic values or negative numbers).
    *   **HTTP 500/503 Errors:** Immediate pager alert if server errors occur (e.g., model loading failure).

---

## 2. Retraining Triggers

The model must be updated systematically to counter concept drift and customer behavior shifts:

1.  **Scheduled Trigger:** Retrain the Gradient Boosting pipeline every **90 days** using a rolling 12-month transaction window.
2.  **Performance Trigger:** Retrain immediately if the live cohort **PR-AUC falls below 0.73** for two consecutive months.
3.  **Data/Business Trigger:** Retrain if there is a major catalog expansion, change in membership tiers (e.g., new loyalty program rules), or pricing model shifts that invalidate old feature representations.

---

## 3. Ethical and Responsible Use Guidelines

Predictions are meant to drive proactive customer success, not punitive decisions. The marketing and CRM teams must adhere to the following rules:

### How to use these Churn Scores (Recommended):
*   **Outreach Prioritization:** Use the `churn_probability` to rank-order customers who should receive highly tailored, high-value retention offers (e.g., prioritizing ₹50,000 budget towards High-LTV customers at high risk).
*   **Customer Support Focus:** Flag customers with high ticket frequencies (`ticket_count_90d >= 3`) and high unresolved issue rates (`negative_ticket_rate_90d > 0.50`) for direct VIP manager resolution.
*   **Personalization:** Align retention outreach with `preferred_category` (e.g., send customized Makeup coupons rather than generic discounts).

### How NOT to use these Churn Scores (Prohibited):
*   **Punitive Treatment:** **Do not** use churn scores to restrict support access, slow down delivery speeds, or degrade service quality for customers flagged as high risk.
*   **Automatic Account Suspension:** **Do not** automatically lock, freeze, or terminate accounts based on predicted churn class. The model operates at an operating threshold of `0.5477` to minimize costly False Negatives (₹120 lost LTV proxy), accepting a small, manageable False Positive rate (₹40 wasted offer proxy). Some flagged customers will stay.
*   **Discriminatory Demographic Actions:** **Do not** use `age_group` or `city_tier` to deny offers or restrict privileges. These features are helpful for contextual classification but must never be used as exclusionary tools.
*   **Direct Customer Exposure:** Never expose raw churn scores or risk classifications to customers. This is an internal CRM optimization tool.
