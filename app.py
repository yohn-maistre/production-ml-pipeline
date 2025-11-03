import os
from pathlib import Path
import joblib
import pandas as pd
import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import uvicorn
import onnxruntime as ort

# Define the path to artifacts using environment variables or a default
ARTIFACT_DIR = Path(os.getenv("ARTIFACT_DIR", "artifacts"))
PREPROCESSOR_PATH = ARTIFACT_DIR / 'preprocessor.joblib'
MODEL_PATH = ARTIFACT_DIR / 'catboost_final.onnx'

# --- Pydantic Model for Input Validation --- 
class ChurnPredictionRequest(BaseModel):
    age: int
    gender: str
    subscription_type: str
    monthly_spend: float
    active_days: int
    support_tickets: int

    class Config:
        schema_extra = {
            "example": {
                "age": 45,
                "gender": "female",
                "subscription_type": "premium",
                "monthly_spend": 85.50,
                "active_days": 25,
                "support_tickets": 0
            }
        }

# --- Load Artifacts at Startup --- 
preprocessor = None
onnx_session = None

app = FastAPI(
    title="Churn Prediction API (ONNX)", 
    version="2.0",
    description="A world-class API for predicting customer churn using an ONNX model."
)

@app.on_event("startup")
def load_artifacts():
    global preprocessor, onnx_session
    try:
        preprocessor = joblib.load(PREPROCESSOR_PATH)
        onnx_session = ort.InferenceSession(str(MODEL_PATH))
        print("Preprocessor and ONNX model loaded successfully.")
    except FileNotFoundError as e:
        print(f"Error loading artifacts: {e}. Ensure artifacts are in {ARTIFACT_DIR.resolve()}")

@app.get("/", summary="Root endpoint for health check")
def read_root():
    return {"message": "Churn Prediction ONNX API is running. Visit /docs for API documentation."}

@app.post("/predict", summary="Get a churn prediction for a single customer")
def predict(request: ChurnPredictionRequest):
    if not preprocessor or not onnx_session:
        raise HTTPException(status_code=503, detail="Model or preprocessor not loaded. Check server logs.")

    # 1. Convert the Pydantic request to a pandas DataFrame
    input_df = pd.DataFrame([request.dict()])

    try:
        # 2. Preprocess the data
        # The preprocessor handles feature engineering and one-hot encoding
        processed_df = preprocessor.transform(input_df)

        # 3. Convert to numpy array of type float32 for ONNX runtime
        input_tensor = processed_df.astype(np.float32).values

        # 4. Run inference with ONNX Runtime
        # The input name must match the name defined during ONNX conversion
        input_name = onnx_session.get_inputs()[0].name
        output_names = [output.name for output in onnx_session.get_outputs()]

        # The output is a list containing the label and the probabilities
        prediction_label, prediction_probabilities = onnx_session.run(output_names, {input_name: input_tensor})

        # 5. Extract the probability of churn (class 1)
        churn_probability = prediction_probabilities[0][1] # [0] for first sample, [1] for class 1

        return {
            "prediction": int(prediction_label[0]),
            "churn_probability": float(churn_probability)
        }
    except Exception as e:
        # Log the error for debugging
        print(f"Prediction error: {e}")
        raise HTTPException(status_code=400, detail=f"An error occurred during prediction: {e}")

# To run this app from the command line, use:
# uvicorn app:app --reload
