import json
import logging
import os
import time
import uuid
from datetime import datetime, timezone

import joblib
from fastapi import FastAPI
from pydantic import BaseModel, Field, field_validator

# Dedicated JSON logger to stdout (avoids Uvicorn formatting conflicts)
logger = logging.getLogger("ml_api")
logger.setLevel(logging.INFO)
if not logger.handlers:
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(handler)
logger.propagate = False

# Tunable via Render Environment Variables without modifying code
CONFIDENCE_THRESHOLD = float(os.getenv("CONFIDENCE_THRESHOLD", "0.55"))

app = FastAPI(title="MLOps Starter API", version="2.0.0")
model = joblib.load("sentiment_model.joblib")

metrics_store = {
    "total_requests": 0,
    "fallback_count": 0,
    "total_latency_ms": 0.0,
    "prediction_counts": {"positive": 0, "negative": 0, "uncertain": 0},
}


class TextRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=1000)

    @field_validator("text")
    @classmethod
    def must_not_be_blank(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("text cannot be empty or whitespace only")
        return cleaned


@app.get("/")
def root():
    return {
        "message": "Sentiment Analysis API is live",
        "docs": "/docs",
        "health": "/health",
        "metrics": "/metrics",
    }


@app.get("/health")
def health_check():
    return {"status": "healthy", "model": "scikit-learn-tfidf-logreg"}


@app.get("/metrics")
def get_metrics():
    total = metrics_store["total_requests"]
    avg_latency = round(metrics_store["total_latency_ms"] / total, 2) if total else 0.0
    fallback_rate = round(metrics_store["fallback_count"] / total, 4) if total else 0.0

    return {
        "total_requests": total,
        "fallback_count": metrics_store["fallback_count"],
        "fallback_rate": fallback_rate,
        "avg_latency_ms": avg_latency,
        "confidence_threshold": CONFIDENCE_THRESHOLD,
        "prediction_counts": metrics_store["prediction_counts"],
    }


@app.post("/predict")
def predict_sentiment(request: TextRequest):
    request_id = str(uuid.uuid4())[:8]
    start_time = time.perf_counter()

    raw_prediction = str(model.predict([request.text])[0])
    confidence = float(max(model.predict_proba([request.text])[0]))
    latency_ms = round((time.perf_counter() - start_time) * 1000, 2)

    fallback_triggered = confidence < CONFIDENCE_THRESHOLD
    final_prediction = "uncertain" if fallback_triggered else raw_prediction

    # Update operational metrics
    metrics_store["total_requests"] += 1
    metrics_store["total_latency_ms"] += latency_ms
    if fallback_triggered:
        metrics_store["fallback_count"] += 1
    metrics_store["prediction_counts"][final_prediction] = (
        metrics_store["prediction_counts"].get(final_prediction, 0) + 1
    )

    # Emit structured JSON log line (logs text length instead of raw user text)
    log_event = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "request_id": request_id,
        "endpoint": "/predict",
        "text_length": len(request.text),
        "raw_prediction": raw_prediction,
        "final_prediction": final_prediction,
        "confidence_score": round(confidence, 4),
        "fallback_triggered": fallback_triggered,
        "latency_ms": latency_ms,
    }
    logger.info(json.dumps(log_event))

    return {
        "request_id": request_id,
        "input_text": request.text,
        "prediction": final_prediction,
        "confidence_score": round(confidence, 4),
        "fallback_triggered": fallback_triggered,
        "latency_ms": latency_ms,
    }