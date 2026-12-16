import main
from fastapi.testclient import TestClient
from main import app

client = TestClient(app)


def test_health_endpoint():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "healthy"


def test_predict_positive_sentiment():
    response = client.post(
        "/predict",
        json={"text": "I love this product, it is awesome"},
    )
    assert response.status_code == 200
    data = response.json()
    assert data["prediction"] == "positive"
    assert 0.0 <= data["confidence_score"] <= 1.0


def test_predict_negative_sentiment():
    response = client.post(
        "/predict",
        json={"text": "Terrible experience, completely broken"},
    )
    assert response.status_code == 200
    data = response.json()
    assert data["prediction"] == "negative"


def test_predict_rejects_missing_text():
    # Sending an empty JSON body must fail Pydantic validation with HTTP 422
    response = client.post("/predict", json={})
    assert response.status_code == 422

def test_predict_rejects_blank_text():
    response = client.post("/predict", json={"text": "   "})
    assert response.status_code == 422


def test_predict_triggers_low_confidence_fallback(monkeypatch):
    monkeypatch.setattr(main, "CONFIDENCE_THRESHOLD", 0.99)
    response = client.post("/predict", json={"text": "I love this product, it is awesome"})
    assert response.status_code == 200
    data = response.json()
    assert data["prediction"] == "uncertain"
    assert data["fallback_triggered"] is True
    assert "latency_ms" in data
    assert "request_id" in data


def test_metrics_endpoint_tracks_requests():
    response = client.get("/metrics")
    assert response.status_code == 200
    data = response.json()
    assert data["total_requests"] >= 1
    assert "avg_latency_ms" in data
    assert "fallback_rate" in data