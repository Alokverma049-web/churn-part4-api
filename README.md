# D2C Customer Churn Intelligence — Part 4: FastAPI Churn Scoring Service

This repository contains the production-ready **FastAPI Churn Scoring Service** (Part 4 of the D2C Customer Churn capstone project). 

The service loads the fitted scikit-learn Gradient Boosting pipeline (`model.pkl`) and metadata (`model_metadata.pkl`) trained in Part 3, exposes high-performance scoring endpoints, validates incoming payloads across 25 engineered demographic and behavioral features, and returns structured predictions with dynamic CRM risk explanations.

---

## 1. Project Directory Structure

```
churn-part4-api/
├── README.md
├── app/
│   ├── __init__.py
│   └── main.py          # FastAPI application & Pydantic schemas
├── model.pkl           # Scikit-learn Pipeline (Copied from Part 3)
├── model_metadata.pkl  # Metadata with feature names & threshold (Copied from Part 3)
├── requirements.txt    # Production & testing dependencies
├── tests/
│   ├── __init__.py
│   └── test_api.py      # Pytest unit testing suite
└── monitoring_plan.md  # Production monitoring & responsible CRM guidelines
```

---

## 2. Setup & Installation

### Prerequisite: Model Artifacts
Ensure that you have copied `model.pkl` and `model_metadata.pkl` from the outputs of `churn-part3-model` into the root directory of this repository.

### Local Environment Setup
1.  **Create a Python Virtual Environment:**
    ```bash
    python -m venv .venv
    ```
2.  **Activate the Environment:**
    *   **Windows (PowerShell):**
        ```powershell
        .venv\Scripts\Activate.ps1
        ```
    *   **macOS / Linux:**
        ```bash
        source .venv/bin/activate
        ```
3.  **Install All Dependencies:**
    ```bash
    pip install -r requirements.txt
    ```

---

## 3. Running the API Server

Start the local development server using `uvicorn`:
```bash
uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

*   **API Root & Health Check:** `http://127.0.0.1:8000/health`
*   **Interactive Swagger Documentation:** `http://127.0.0.1:8000/docs` (Test requests directly in your browser)
*   **Alternative ReDoc UI:** `http://127.0.0.1:8000/redoc`

---

## 4. API Endpoints Reference

### A. Health Check
*   **Endpoint:** `GET /health`
*   **Response (Success):**
    ```json
    {
      "status": "ok",
      "model_loaded": true,
      "operating_threshold": 0.5477,
      "error": null
    }
    ```

### B. Single Customer Scoring
*   **Endpoint:** `POST /predict`
*   **Sample Payload:**
    ```json
    {
      "customer_id": "CUST_00012",
      "city_tier": "Tier 1",
      "age_group": "25-34",
      "acquisition_channel": "Instagram",
      "loyalty_tier": "Silver",
      "preferred_category": "Makeup",
      "marketing_consent": "Yes",
      "recency_days": 115,
      "frequency_180d": 1,
      "monetary_180d": 45.0,
      "return_rate_180d": 0.40,
      "avg_discount_pct_180d": 0.15,
      "avg_rating_180d": 2.5,
      "category_diversity_180d": 1,
      "ticket_count_90d": 4,
      "negative_ticket_rate_90d": 0.75,
      "avg_resolution_hours_90d": 12.0,
      "days_since_signup": 180,
      "sessions_30d": 0,
      "product_views_30d": 0,
      "cart_adds_30d": 0,
      "wishlist_adds_30d": 0,
      "abandoned_carts_30d": 1,
      "email_opens_30d": 1,
      "campaign_clicks_30d": 0,
      "last_visit_days_ago": 35
    }
    ```
*   **Sample Response:**
    ```json
    {
      "customer_id": "CUST_00012",
      "churn_probability": 0.7924,
      "predicted_class": 1,
      "risk_level": "high",
      "risk_explanation": "Risk factors: no purchase in 115 days; high ticket frequency (4 tickets in 90 days); unresolved customer support issues (75%); high return activity (40%); dissatisfied review rating history (2.5 stars); complete web inactivity (0 sessions in last 30 days); inactive in app/web for 35 days."
    }
    ```

### C. Batch Customer Scoring (Up to 1,000 Records)
*   **Endpoint:** `POST /batch_predict`
*   **Sample Payload:**
    ```json
    {
      "customers": [
        { ...customer_1_data... },
        { ...customer_2_data... }
      ]
    }
    ```
*   **Sample Response:**
    ```json
    {
      "predictions": [
        {
          "customer_id": "CUST_1",
          "churn_probability": 0.8123,
          "predicted_class": 1,
          "risk_level": "high",
          "risk_explanation": "Risk factors: no purchase in 120 days; no recent web activity (0 sessions in 30 days)."
        },
        {
          "customer_id": "CUST_2",
          "churn_probability": 0.1245,
          "predicted_class": 0,
          "risk_level": "low",
          "risk_explanation": "Risk factors: consistent positive customer engagement indicators."
        }
      ]
    }
    ```

---

## 5. Running the Unit Tests

Automated tests are developed using `pytest` and FastAPI's `TestClient` to validate health check logic, low/high-risk predictions, batch queries, and schema-boundary validation errors (HTTP 422).

Execute all tests locally:
```bash
pytest tests/test_api.py -v
```

All 6 core test suites will execute synchronously, verifying that Pydantic properly blocks negative spending limits or invalid float limits (e.g., return rates > 100%) and that prediction logic adheres strictly to the optimized classification threshold.
