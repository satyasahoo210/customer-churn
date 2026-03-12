from fastapi import FastAPI
import pandas as pd
import joblib
from pydantic import BaseModel
import os

# 1. Load the pipeline if exists
model_path = "models/churn_model_v1.pkl"  # Can be loaded from a .env file / config in the run time in production
if not os.path.exists(model_path):
    raise FileNotFoundError(
        f"{model_path} does not exists. Run the `jupyter notebook` to generate the model"
    )
model = joblib.load(model_path)

app = FastAPI(title="Telecom Churn Prediction API")


# 2. the input schema
class CustomerData(BaseModel):
    tenure: int
    MonthlyCharges: float
    total_services: int
    Contract: str
    PaymentMethod: str
    InternetService: str


@app.get("/")
def home():
    return {"message": "Churn Prediction API is running."}


@app.post("/predict")
def predict_churn(data: CustomerData):
    # Convert input data to DataFrame for the pipeline
    input_df = pd.DataFrame([data.model_dump()])

    # The pipeline handles scaling and encoding internally!
    prediction = model.predict(input_df)
    probability = model.predict_proba(input_df)[:, 1]

    return {
        "churn_prediction": int(prediction[0]),
        "churn_probability": round(float(probability[0]), 4),
        "status": "High Risk" if prediction[0] == 1 else "Low Risk",
    }
