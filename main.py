from fastapi import FastAPI
from pydantic import BaseModel
from transformers import pipeline

app = FastAPI(title="MLOps Starter API - DistilBERT")

MODEL_NAME = "distilbert/distilbert-base-uncased-finetuned-sst-2-english"

# Load the pre-trained model once when the server starts
classifier = pipeline("sentiment-analysis", model=MODEL_NAME)

class TextRequest(BaseModel):
    text: str

@app.get("/health")
def health_check():
    return {"status": "healthy", "model": MODEL_NAME}

@app.post("/predict")
def predict_sentiment(request: TextRequest):
    # truncation=True prevents crashes if a user sends a very long paragraph
    result = classifier(request.text, truncation=True)[0]

    return {
        "input_text": request.text,
        "prediction": result["label"].lower(),
        "confidence_score": round(float(result["score"]), 4)
    }