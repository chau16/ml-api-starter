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