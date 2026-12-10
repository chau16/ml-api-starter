import joblib
from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI(title="MLOps Starter API")

# Load the trained model once when the server starts
model = joblib.load("sentiment_model.joblib")

class TextRequest(BaseModel):
    text: str

@app.get("/health")
def health_check():
    return {"status": "healthy"}

@app.post("/predict")
def predict_sentiment(request: TextRequest):
    prediction = model.predict([request.text])[0]
    confidence = float(max(model.predict_proba([request.text])[0]))

    return {
        "input_text": request.text,
        "prediction": prediction,
        "confidence_score": round(confidence, 2)
    }