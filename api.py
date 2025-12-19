from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import joblib
import pandas as pd
import uvicorn

app = FastAPI(title="Adult Income Predictor")

# Load the best model
try:
    model = joblib.load("best_model.pkl")
except:
    model = None

# MUST match the features in your train_experiments.py
class IncomeInput(BaseModel):
    age: int
    education: int
    educational_num: int
    marital_status: int
    gender: int
    workclass: int
    occupation: int
    hours_per_week: int

@app.get("/")
def home():
    return {"message": "API is online. Model loaded: " + str(model is not None)}

@app.post("/predict")
def predict(data: IncomeInput):
    if model is None:
        raise HTTPException(status_code=500, detail="Model file not found")
    
    try:
        # 1. Convert to DataFrame
        df = pd.DataFrame([data.dict()])
        
        # 2. Prediction
        prediction = model.predict(df)
        
        # 3. Confidence (Only if the model supports it)
        try:
            confidence = model.predict_proba(df).max()
        except:
            confidence = 1.0 # Default for models without proba (like some SVMs)
            
        result = ">50K" if prediction[0] == 1 else "<=50K"
        
        return {
            "prediction": result,
            "confidence": float(confidence)
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)