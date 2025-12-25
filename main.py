from fastapi import FastAPI
import numpy as np
import joblib
from tensorflow.keras.models import load_model
from utils import derive_costs
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI(title="Construction Cost Estimation API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],        # allow all origins (for development)
    allow_credentials=True,
    allow_methods=["*"],        # allow POST, OPTIONS, etc.
    allow_headers=["*"],        # allow all headers
)


# --------------------------------------------------
# Load NEW model and scaler
# --------------------------------------------------
model = load_model("cost_per_sqft_model.keras")
scaler_X = joblib.load("scaler_X.pkl")

# --------------------------------------------------
# Features USED BY THE MODEL (NO AREA)
# --------------------------------------------------
FEATURES = ["Material_Category", "Location_Index", "Year", "Quarter", "Total_Built_up_Area"]

@app.post("/predict")
def predict_cost(data: dict):
    # Build ML input
    X = np.array([[data[f] for f in FEATURES]])
    X_scaled = scaler_X.transform(X)

    # DNN predicts ₹/sqft directly
    cost_index = float(model.predict(X_scaled)[0][0])

    # Dataset-calibrated conversion
    INR_PER_INDEX = 28   # <-- compute once, then fix

    cost_per_sqft_inr = cost_index * INR_PER_INDEX

    area = data["Total_Built_up_Area"]
    total_cost = cost_per_sqft_inr * area

    breakdown = derive_costs(total_cost)

    return {
        "cost_per_sqft_inr": round(cost_per_sqft_inr, 2),
        "predicted_total_cost": round(total_cost, 2),
        **breakdown
    }
