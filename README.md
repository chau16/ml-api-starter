# Sentiment Analysis MLOps API (`ml-api-starter`)

![CI Pipeline](https://github.com/chau16/ml-api-starter/actions/workflows/ci.yml/badge.svg)
![Python](https://img.shields.io/badge/Python-3.11-blue)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-Containerized-2496ED?logo=docker&logoColor=white)
![MLflow](https://img.shields.io/badge/MLflow-Experiment%20Tracking-0194E2)

An end-to-end containerized sentiment classification API built with **FastAPI**, **scikit-learn**, **MLflow**, **Docker**, **GitHub Actions**, and **Render**. Designed as a lightweight production MLOps pipeline with automated API testing, experiment tracking, model versioning, and CI-gated cloud deployment.

## Live API

* **Interactive Swagger UI (`/docs`):** `https://ml-api-starter-zuhj.onrender.com/docs`
* **Health Check (`/health`):** `https://ml-api-starter-zuhj.onrender.com/health`

> **Note:** Hosted on Render's free tier (512 MB RAM). If the service has been idle for 15+ minutes, the first request takes ~50–60 seconds to spin back up; subsequent requests respond immediately.

## Architecture & MLOps Pipeline

```mermaid
flowchart LR
    A["reviews.csv + train.py"] -->|"Log params & metrics"| B["MLflow Tracking & Registry"]
    B -->|"Export @champion"| C["sentiment_model.joblib"]
    C --> D["FastAPI + Dockerfile"]
    D -->|"git push"| E["GitHub Actions CI"]
    E -->|"pytest + docker build"| F{"CI Passed?"}
    F -->|"Yes"| G["Render Cloud Deploy"]
    F -->|"No"| H["Deploy Blocked"]
    G --> I["Live API (/predict, /docs)"]
```

1. **Training & Experimentation:** `train.py` trains a TF-IDF + Logistic Regression pipeline via CLI flags (`--ngram-max`, `--c-value`), logging parameters, metrics (accuracy, precision, recall, F1), and model artifacts to a local SQLite-backed **MLflow** tracking store.
2. **Model Registry:** Winning runs are registered under `sentiment-classifier` with the `@champion` alias and exported to `sentiment_model.joblib` for lightweight inference (<200 MB RAM).
3. **API Serving:** `main.py` serves predictions via **FastAPI** with **Pydantic** request validation (`422` on malformed payloads) and a `/health` readiness endpoint.
4. **CI/CD Automation:** Every push or pull request to `main` triggers **GitHub Actions** (`.github/workflows/ci.yml`), which runs the `pytest` suite and validates the Docker build before **Render** deploys the updated container.

## Tech Stack

| Layer | Tools |
|---|---|
| **ML & Data** | `scikit-learn` (TF-IDF + Logistic Regression), `pandas`, `joblib` |
| **Experiment Tracking** | MLflow 3 (SQLite backend + Model Registry aliases) |
| **API & Validation** | FastAPI, Uvicorn, Pydantic |
| **Testing** | `pytest`, `httpx` (`FastAPI TestClient`) |
| **Containerization** | Docker (`python:3.11-slim`, dynamic `$PORT` binding) |
| **CI/CD & Hosting** | GitHub Actions, Render (Docker Web Service) |

## API Usage

### Health Check

```bash
curl https://ml-api-starter-zuhj.onrender.com/health
```

**Response:**
```json
{
  "status": "healthy",
  "model": "scikit-learn-tfidf-logreg"
}
```

### Sentiment Prediction

```bash
curl -X POST "https://https://ml-api-starter-zuhj.onrender.com/" \
  -H "Content-Type: application/json" \
  -d '{"text": "I love this product, it is awesome"}'
```

**Response:**
```json
{
  "input_text": "I love this product, it is awesome",
  "prediction": "positive",
  "confidence_score": 0.6412
}
```

## Project Structure

```text
ml-api-starter/
├── .github/
│   └── workflows/
│       └── ci.yml              # Automated pytest + Docker build pipeline
├── main.py                     # FastAPI app (/health, /predict)
├── train.py                    # Parameterized training script with MLflow logging
├── test_main.py                # Automated API & validation tests
├── reviews.csv                 # Labeled training dataset
├── sentiment_model.joblib      # Serialized scikit-learn pipeline
├── requirements.txt            # Production runtime dependencies
├── Dockerfile                  # Lightweight container build for local & cloud
└── .gitignore                  # Excludes venv and local MLflow artifacts
```

## Local Development

### 1. Clone and Set Up Environment

```bash
git clone [https://github.com/chau16/ml-api-starter.git](https://github.com/chau16/ml-api-starter.git)
cd ml-api-starter
python -m venv venv
# Windows:
venv\Scripts\activate
# macOS / Linux:
# source venv/bin/activate

pip install -r requirements.txt
pip install pytest httpx mlflow pandas
```

### 2. Run Experiments with MLflow

```bash
python train.py --ngram-max 1 --c-value 1.0
python train.py --ngram-max 2 --c-value 5.0

# Launch the local MLflow dashboard at [http://127.0.0.1:5000](http://127.0.0.1:5000)
python -m mlflow server --backend-store-uri sqlite:///mlflow.db --port 5000
```

### 3. Run the API Locally

```bash
uvicorn main:app --reload
# Swagger UI available at [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)
```

### 4. Run Automated Tests

```bash
python -m pytest -v
```

### 5. Build and Run with Docker

```bash
docker build -t ml-api-starter .
docker run -p 8000:8000 ml-api-starter
```
