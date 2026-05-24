from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from typing import List, Literal, Optional
import joblib
import numpy as np
import pandas as pd
import os
from pathlib import Path

app = FastAPI(
    title="Churn Scoring API",
    description="D2C Customer Churn Prediction Service with 25 behavioral and demographic features.",
    version="1.0.0"
)

# ── LOAD MODEL & METADATA ─────────────────────────────────────────────
BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = os.environ.get("MODEL_PATH", str(BASE_DIR / "model.pkl"))
METADATA_PATH = os.environ.get("METADATA_PATH", str(BASE_DIR / "model_metadata.pkl"))

# Absolute fallback lists in case of loading issues in isolated environments
FALLBACK_FEATURE_COLS = [
    'city_tier', 'age_group', 'acquisition_channel', 'loyalty_tier', 'preferred_category', 
    'marketing_consent', 'recency_days', 'frequency_180d', 'monetary_180d', 'return_rate_180d', 
    'avg_discount_pct_180d', 'avg_rating_180d', 'category_diversity_180d', 'ticket_count_90d', 
    'negative_ticket_rate_90d', 'avg_resolution_hours_90d', 'days_since_signup', 'sessions_30d', 
    'product_views_30d', 'cart_adds_30d', 'wishlist_adds_30d', 'abandoned_carts_30d', 
    'email_opens_30d', 'campaign_clicks_30d', 'last_visit_days_ago'
]
FALLBACK_THRESHOLD = 0.5477

try:
    if os.path.exists(MODEL_PATH) and os.path.exists(METADATA_PATH):
        model = joblib.load(MODEL_PATH)
        metadata = joblib.load(METADATA_PATH)
        FEATURE_COLS = metadata.get("feature_columns", FALLBACK_FEATURE_COLS)
        THRESHOLD = metadata.get("threshold", FALLBACK_THRESHOLD)
        model_loaded = True
        error_message = None
    else:
        # Fallback to allow API documentation startup even if model isn't built
        model = None
        FEATURE_COLS = FALLBACK_FEATURE_COLS
        THRESHOLD = FALLBACK_THRESHOLD
        model_loaded = False
        error_message = f"Model or Metadata not found. Paths checked: {MODEL_PATH}, {METADATA_PATH}."
except Exception as e:
    model = None
    FEATURE_COLS = FALLBACK_FEATURE_COLS
    THRESHOLD = FALLBACK_THRESHOLD
    model_loaded = False
    error_message = f"Error loading model artifacts: {str(e)}"

# ── SCHEMAS ───────────────────────────────────────────────────────────
class CustomerFeatures(BaseModel):
    customer_id: str = Field(..., description="Unique customer identifier")
    
    # Categorical Features (matching actual training unique values)
    city_tier: Literal["Tier 1", "Tier 2", "Tier 3"] = Field(..., description="Tier of the customer's city")
    age_group: Literal["18-24", "25-34", "35-44", "45+"] = Field(..., description="Age classification group")
    acquisition_channel: Literal["Instagram", "Marketplace", "Influencer", "Google Search", "Organic", "Referral"] = Field(..., description="Signup source channel")
    loyalty_tier: Optional[Literal["Silver", "Gold", "Platinum"]] = Field(None, description="Loyalty program tier (can be null)")
    preferred_category: Literal["Makeup", "Hair Care", "Skin Care", "Fragrance", "Baby Care", "Wellness"] = Field(..., description="Most purchased product category")
    marketing_consent: Literal["Yes", "No"] = Field(..., description="Customer opted-in to receive campaigns")
    
    # RFM & Behavioral Features (180d)
    recency_days: int = Field(..., ge=0, description="Days since last order snapshot")
    frequency_180d: int = Field(..., ge=0, description="Number of orders in the last 180 days")
    monetary_180d: float = Field(..., ge=0.0, description="Total spent in last 180 days")
    return_rate_180d: float = Field(..., ge=0.0, le=1.0, description="Fraction of orders returned")
    avg_discount_pct_180d: float = Field(..., ge=0.0, le=1.0, description="Average discount rate utilized")
    avg_rating_180d: float = Field(..., ge=0.0, le=5.0, description="Average review rating left")
    category_diversity_180d: int = Field(..., ge=0, description="Count of unique categories purchased")
    
    # Customer Support Features (90d)
    ticket_count_90d: int = Field(..., ge=0, description="Total support tickets raised")
    negative_ticket_rate_90d: float = Field(..., ge=0.0, le=1.0, description="Fraction of support issues labeled negative/unresolved")
    avg_resolution_hours_90d: float = Field(..., ge=0.0, description="Average time taken to resolve support tickets")
    
    # Web & Campaign Engagement Features (30d)
    days_since_signup: int = Field(..., ge=0, description="Total lifespan of account in days")
    sessions_30d: int = Field(..., ge=0, description="App/Web sessions in the last 30 days")
    product_views_30d: int = Field(..., ge=0, description="Product page visits")
    cart_adds_30d: int = Field(..., ge=0, description="Items added to shopping cart")
    wishlist_adds_30d: int = Field(..., ge=0, description="Items added to wishlist")
    abandoned_carts_30d: int = Field(..., ge=0, description="Identified high-intent shopping sessions without checkout")
    email_opens_30d: int = Field(..., ge=0, description="Marketing emails opened")
    campaign_clicks_30d: int = Field(..., ge=0, description="Promotional link clicks")
    last_visit_days_ago: int = Field(..., ge=0, description="Days since last app/web engagement")

    model_config = {
        "json_schema_extra": {
            "example": {
                "customer_id": "CUST_TEST_001",
                "city_tier": "Tier 1",
                "age_group": "25-34",
                "acquisition_channel": "Instagram",
                "loyalty_tier": "Silver",
                "preferred_category": "Makeup",
                "marketing_consent": "Yes",
                "recency_days": 15,
                "frequency_180d": 3,
                "monetary_180d": 145.50,
                "return_rate_180d": 0.10,
                "avg_discount_pct_180d": 0.05,
                "avg_rating_180d": 4.50,
                "category_diversity_180d": 2,
                "ticket_count_90d": 1,
                "negative_ticket_rate_90d": 0.0,
                "avg_resolution_hours_90d": 2.50,
                "days_since_signup": 365,
                "sessions_30d": 12,
                "product_views_30d": 45,
                "cart_adds_30d": 6,
                "wishlist_adds_30d": 2,
                "abandoned_carts_30d": 1,
                "email_opens_30d": 8,
                "campaign_clicks_30d": 2,
                "last_visit_days_ago": 2
            }
        }
    }

class PredictionResponse(BaseModel):
    customer_id: str
    churn_probability: float
    predicted_class: int
    risk_level: Literal["low", "medium", "high"]
    risk_explanation: str

class BatchRequest(BaseModel):
    customers: List[CustomerFeatures]

class BatchResponse(BaseModel):
    predictions: List[PredictionResponse]

# ── HELPERS ───────────────────────────────────────────────────────────
def make_explanation(features: CustomerFeatures, prob: float) -> str:
    """Translates numeric features into a human-readable reason of churn risk."""
    reasons = []
    if features.recency_days > 90:
        reasons.append(f"no purchase in {features.recency_days} days")
    if features.ticket_count_90d >= 3:
        reasons.append(f"high ticket frequency ({features.ticket_count_90d} tickets in 90 days)")
    if features.negative_ticket_rate_90d > 0.5:
        reasons.append(f"unresolved customer support issues ({features.negative_ticket_rate_90d:.0%})")
    if features.return_rate_180d > 0.3:
        reasons.append(f"high return activity ({features.return_rate_180d:.0%})")
    if 0 < features.avg_rating_180d < 3.0:
        reasons.append(f"dissatisfied review rating history ({features.avg_rating_180d:.1f} stars)")
    if features.sessions_30d == 0:
        reasons.append("complete web inactivity (0 sessions in last 30 days)")
    if features.abandoned_carts_30d >= 3:
        reasons.append(f"multiple abandoned checkouts recently ({features.abandoned_carts_30d})")
    if features.last_visit_days_ago > 30:
        reasons.append(f"inactive in app/web for {features.last_visit_days_ago} days")
        
    if not reasons:
        if prob >= THRESHOLD:
            reasons.append("cumulative decline across multiple behavioral indicators")
        else:
            reasons.append("consistent positive customer engagement indicators")
            
    return "Risk factors: " + "; ".join(reasons) + "."

def determine_risk_level(prob: float) -> str:
    """Classifies risk into low, medium, and high using optimized Part 3 operating point."""
    if prob >= 0.75:
        return "high"
    if prob >= THRESHOLD:
        return "medium"
    return "low"

def score_one(features: CustomerFeatures) -> PredictionResponse:
    """Applies loaded scikit-learn Gradient Boosting model pipeline to make prediction."""
    if not model_loaded or model is None:
        raise RuntimeError(f"Prediction unavailable. Model failed to load: {error_message}")
        
    # Build dataframe ensuring correct column names and order matching pipeline fit
    row_dict = {col: getattr(features, col) for col in FEATURE_COLS}
    row_df = pd.DataFrame([row_dict])
    
    # Run prediction through Pipeline
    prob = float(model.predict_proba(row_df)[0][1])
    pred = int(prob >= THRESHOLD)
    
    return PredictionResponse(
        customer_id=features.customer_id,
        churn_probability=round(prob, 4),
        predicted_class=pred,
        risk_level=determine_risk_level(prob),
        risk_explanation=make_explanation(features, prob)
    )

# ── ENDPOINTS ─────────────────────────────────────────────────────────
@app.get("/health")
def health():
    """Checks API health and verifies that model artifacts are loaded successfully."""
    return {
        "status": "ok" if model_loaded else "degraded",
        "model_loaded": model_loaded,
        "operating_threshold": THRESHOLD,
        "error": error_message
    }

@app.post("/predict", response_model=PredictionResponse)
def predict(customer: CustomerFeatures):
    """Scores a single customer and returns their churn probability and risk level explanation."""
    try:
        return score_one(customer)
    except RuntimeError as re:
        raise HTTPException(status_code=503, detail=str(re))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Inference pipeline execution error: {str(e)}")

@app.post("/batch_predict", response_model=BatchResponse)
def batch_predict(request: BatchRequest):
    """Scores a batch of customers (maximum 1,000 customers per request)."""
    if len(request.customers) == 0:
        raise HTTPException(status_code=400, detail="No customer records were provided in the request batch.")
    if len(request.customers) > 1000:
        raise HTTPException(status_code=400, detail="Batch size limit exceeded. A maximum of 1,000 customers can be scored per request.")
        
    try:
        predictions = [score_one(c) for c in request.customers]
        return BatchResponse(predictions=predictions)
    except RuntimeError as re:
        raise HTTPException(status_code=503, detail=str(re))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Batch inference execution error: {str(e)}")
