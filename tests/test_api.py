from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)

def test_health():
    """Verifies GET /health returns 200 OK and correct JSON structure."""
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] in ["ok", "degraded"]
    assert "model_loaded" in data
    assert "operating_threshold" in data

def test_predict_high_risk():
    """Verifies that an inactive, unhappy customer receives high churn probability and class 1 prediction."""
    payload = {
        "customer_id": "CUST_HIGH_001",
        "city_tier": "Tier 1",
        "age_group": "18-24",
        "acquisition_channel": "Instagram",
        "loyalty_tier": None,
        "preferred_category": "Makeup",
        "marketing_consent": "Yes",
        "recency_days": 150,               # high recency
        "frequency_180d": 1,
        "monetary_180d": 25.0,
        "return_rate_180d": 0.50,          # high return rate
        "avg_discount_pct_180d": 0.40,
        "avg_rating_180d": 2.0,            # dissatisfied rating
        "category_diversity_180d": 1,
        "ticket_count_90d": 5,             # many tickets
        "negative_ticket_rate_90d": 0.80,  # high dissatisfaction rate
        "avg_resolution_hours_90d": 48.0,
        "days_since_signup": 150,
        "sessions_30d": 0,                 # no activity
        "product_views_30d": 0,
        "cart_adds_30d": 0,
        "wishlist_adds_30d": 0,
        "abandoned_carts_30d": 1,
        "email_opens_30d": 1,
        "campaign_clicks_30d": 0,
        "last_visit_days_ago": 45          # inactive
    }
    response = client.post("/predict", json=payload)
    
    # If model is loaded, we verify output fields, else we expect 503 (Model unavailable) or 200 with fallback
    # Since we are executing tests in the environment where model.pkl was copied, it should load successfully and return 200
    assert response.status_code == 200
    data = response.json()
    assert data["customer_id"] == "CUST_HIGH_001"
    assert "churn_probability" in data
    assert data["predicted_class"] == 1
    assert data["risk_level"] in ["medium", "high"]
    assert "Risk factors: " in data["risk_explanation"]

def test_predict_low_risk():
    """Verifies that an active, loyal customer receives low churn probability and class 0 prediction."""
    payload = {
        "customer_id": "CUST_LOW_002",
        "city_tier": "Tier 1",
        "age_group": "25-34",
        "acquisition_channel": "Google Search",
        "loyalty_tier": "Gold",
        "preferred_category": "Makeup",
        "marketing_consent": "Yes",
        "recency_days": 3,                 # extremely active
        "frequency_180d": 18,
        "monetary_180d": 1250.0,
        "return_rate_180d": 0.02,
        "avg_discount_pct_180d": 0.10,
        "avg_rating_180d": 4.8,            # extremely satisfied
        "category_diversity_180d": 5,
        "ticket_count_90d": 0,
        "negative_ticket_rate_90d": 0.0,
        "avg_resolution_hours_90d": 0.0,
        "days_since_signup": 450,
        "sessions_30d": 28,                # highly active
        "product_views_30d": 112,
        "cart_adds_30d": 22,
        "wishlist_adds_30d": 8,
        "abandoned_carts_30d": 0,
        "email_opens_30d": 14,
        "campaign_clicks_30d": 6,
        "last_visit_days_ago": 1
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["customer_id"] == "CUST_LOW_002"
    assert data["predicted_class"] == 0
    assert data["risk_level"] == "low"

def test_invalid_return_rate():
    """Verifies that out-of-bound float values (e.g. return_rate_180d > 1.0) trigger HTTP 422 (Unprocessable Entity)."""
    payload = {
        "customer_id": "CUST_BAD_003",
        "city_tier": "Tier 1",
        "age_group": "25-34",
        "acquisition_channel": "Instagram",
        "loyalty_tier": "Silver",
        "preferred_category": "Makeup",
        "marketing_consent": "Yes",
        "recency_days": 15,
        "frequency_180d": 2,
        "monetary_180d": 100.0,
        "return_rate_180d": 1.5,           # invalid: must be <= 1.0
        "avg_discount_pct_180d": 0.05,
        "avg_rating_180d": 4.0,
        "category_diversity_180d": 2,
        "ticket_count_90d": 1,
        "negative_ticket_rate_90d": 0.0,
        "avg_resolution_hours_90d": 2.0,
        "days_since_signup": 120,
        "sessions_30d": 5,
        "product_views_30d": 15,
        "cart_adds_30d": 2,
        "wishlist_adds_30d": 1,
        "abandoned_carts_30d": 0,
        "email_opens_30d": 3,
        "campaign_clicks_30d": 1,
        "last_visit_days_ago": 5
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 422

def test_invalid_categorical_value():
    """Verifies that an invalid categorical value (e.g., Tier 4 for city_tier) triggers HTTP 422."""
    payload = {
        "customer_id": "CUST_BAD_004",
        "city_tier": "Tier 4",             # invalid: Literal restricts to Tier 1, 2, 3
        "age_group": "25-34",
        "acquisition_channel": "Instagram",
        "loyalty_tier": "Silver",
        "preferred_category": "Makeup",
        "marketing_consent": "Yes",
        "recency_days": 15,
        "frequency_180d": 2,
        "monetary_180d": 100.0,
        "return_rate_180d": 0.1,
        "avg_discount_pct_180d": 0.05,
        "avg_rating_180d": 4.0,
        "category_diversity_180d": 2,
        "ticket_count_90d": 1,
        "negative_ticket_rate_90d": 0.0,
        "avg_resolution_hours_90d": 2.0,
        "days_since_signup": 120,
        "sessions_30d": 5,
        "product_views_30d": 15,
        "cart_adds_30d": 2,
        "wishlist_adds_30d": 1,
        "abandoned_carts_30d": 0,
        "email_opens_30d": 3,
        "campaign_clicks_30d": 1,
        "last_visit_days_ago": 5
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 422

def test_batch_predict():
    """Verifies that /batch_predict correctly processes multiple customers in a single request."""
    payload = {
        "customers": [
            {
                "customer_id": "B001",
                "city_tier": "Tier 1",
                "age_group": "18-24",
                "acquisition_channel": "Instagram",
                "loyalty_tier": None,
                "preferred_category": "Makeup",
                "marketing_consent": "Yes",
                "recency_days": 150,
                "frequency_180d": 1,
                "monetary_180d": 25.0,
                "return_rate_180d": 0.50,
                "avg_discount_pct_180d": 0.40,
                "avg_rating_180d": 2.0,
                "category_diversity_180d": 1,
                "ticket_count_90d": 5,
                "negative_ticket_rate_90d": 0.80,
                "avg_resolution_hours_90d": 48.0,
                "days_since_signup": 150,
                "sessions_30d": 0,
                "product_views_30d": 0,
                "cart_adds_30d": 0,
                "wishlist_adds_30d": 0,
                "abandoned_carts_30d": 1,
                "email_opens_30d": 1,
                "campaign_clicks_30d": 0,
                "last_visit_days_ago": 45
            },
            {
                "customer_id": "B002",
                "city_tier": "Tier 1",
                "age_group": "25-34",
                "acquisition_channel": "Google Search",
                "loyalty_tier": "Platinum",
                "preferred_category": "Makeup",
                "marketing_consent": "Yes",
                "recency_days": 3,
                "frequency_180d": 18,
                "monetary_180d": 1250.0,
                "return_rate_180d": 0.02,
                "avg_discount_pct_180d": 0.10,
                "avg_rating_180d": 4.8,
                "category_diversity_180d": 5,
                "ticket_count_90d": 0,
                "negative_ticket_rate_90d": 0.0,
                "avg_resolution_hours_90d": 0.0,
                "days_since_signup": 450,
                "sessions_30d": 28,
                "product_views_30d": 112,
                "cart_adds_30d": 22,
                "wishlist_adds_30d": 8,
                "abandoned_carts_30d": 0,
                "email_opens_30d": 14,
                "campaign_clicks_30d": 6,
                "last_visit_days_ago": 1
            }
        ]
    }
    response = client.post("/batch_predict", json=payload)
    assert response.status_code == 200
    data = response.json()
    predictions = data["predictions"]
    assert len(predictions) == 2
    assert predictions[0]["customer_id"] == "B001"
    assert predictions[0]["predicted_class"] == 1
    assert predictions[1]["customer_id"] == "B002"
    assert predictions[1]["predicted_class"] == 0

def test_batch_empty_payload():
    """Verifies that an empty batch request triggers HTTP 400."""
    payload = {"customers": []}
    response = client.post("/batch_predict", json=payload)
    assert response.status_code == 400
