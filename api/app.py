import os
import joblib
import pandas as pd
from pathlib import Path
from typing import List, Dict, Any
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

app = FastAPI(title="Income Prediction API")

# --- DEBUGGING: PRINT FILES IN CONTAINER ---
print("--- CONTAINER DEBUG INFO ---")
print(f"Current Working Directory: {os.getcwd()}")
print(f"Files found in this directory: {os.listdir('.')}")
print("----------------------------")

# Model is mounted at /app/models from host; point to that location
MODEL_PATH = Path("models/best_model.pkl")

def load_trained_model():
    if not MODEL_PATH.exists():
        # This will now show up in 'docker logs housing-api'
        print(f"CRITICAL ERROR: {MODEL_PATH} not found. Available: {os.listdir('.')}")
        return None
    try:
        return joblib.load(MODEL_PATH)
    except Exception as e:
        print(f"Error loading model: {e}")
        return None

model = load_trained_model()

class PersonData(BaseModel):
    age: int
    education: str
    educational_num: int
    marital_status: str
    gender: str
    workclass: str
    occupation: str
    hours_per_week: int

    model_config = {
        "json_schema_extra": {
            "example": {
                "age": 35, "education": "Bachelors", "educational_num": 13,
                "marital_status": "Married-civ-spouse", "gender": "Male",
                "workclass": "Private", "occupation": "Exec-managerial", "hours_per_week": 45
            }
        }
    }

class PredictRequest(BaseModel):
    instances: List[PersonData]

@app.get("/health")
def health_check():
    if model is None:
        # This causes the 503 error you saw
        raise HTTPException(status_code=503, detail="Model file not found inside container")
    return {"status": "healthy"}

@app.post("/predict")
def predict(request: PredictRequest):
    if model is None:
        raise HTTPException(status_code=500, detail="Model not loaded")
    
    input_data = [item.model_dump() for item in request.instances]
    X = pd.DataFrame(input_data)
    
    categorical_cols = ['education', 'marital_status', 'gender', 'workclass', 'occupation']
    for col in categorical_cols:
        if col in X.columns:
            X[col] = X[col].astype('category').cat.codes

    column_order = ['age', 'education', 'educational_num', 'marital_status', 'gender', 'workclass', 'occupation', 'hours_per_week']
    X = X[column_order]

    raw_preds = model.predict(X)
    labels_list = [">50K" if p == 1 else "<=50K" for p in raw_preds]

    return {"predictions": [int(p) for p in raw_preds], "labels": labels_list}
