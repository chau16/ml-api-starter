from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI(title="MLOps Starter API")

class TextRequest(BaseModel):
    text: str

@app.get("/health")
def health_check():
    return {"status": "healthy"}

@app.post("/predict")
def predict_sentiment(request: TextRequest):
    positive_words = ["good", "great", "awesome", "love", "fast"]
    score = sum(word in request.text.lower() for word in positive_words)
    sentiment = "positive" if score > 0 else "neutral_or_negative"

    return {
        "input_text": request.text,
        "prediction": sentiment,
        "confidence_score": min(0.5 + (score * 0.15), 0.99)
    }