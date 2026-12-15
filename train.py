import argparse
import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

# 1. Read experiment settings from the terminal
parser = argparse.ArgumentParser()
parser.add_argument("--ngram-max", type=int, default=1)
parser.add_argument("--c-value", type=float, default=1.0)
args = parser.parse_args()

# 2. Store tracking metadata in a local SQLite database and name the experiment
mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("sentiment-classifier")

# 3. Load and split your CSV dataset
df = pd.read_csv("reviews.csv").dropna()
X_train, X_test, y_train, y_test = train_test_split(
    df["text"], df["label"], test_size=0.2, random_state=42, stratify=df["label"]
)

# 4. Track everything inside an MLflow run
with mlflow.start_run():
    # Log Parameters (inputs/settings you chose)
    mlflow.log_param("ngram_max", args.ngram_max)
    mlflow.log_param("C", args.c_value)
    mlflow.log_param("dataset_rows", len(df))

    # Train the model
    model = Pipeline([
        ("vectorizer", TfidfVectorizer(ngram_range=(1, args.ngram_max))),
        ("classifier", LogisticRegression(alpha=1.0 / args.c_value)),
    ])
    model.fit(X_train, y_train)

    # Evaluate on unseen test reviews
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, pos_label="positive", zero_division=0)
    recall = recall_score(y_test, y_pred, pos_label="positive", zero_division=0)
    f1 = f1_score(y_test, y_pred, pos_label="positive", zero_division=0)

    # Log Metrics (scores the model achieved)
    mlflow.log_metric("accuracy", accuracy)
    mlflow.log_metric("precision", precision)
    mlflow.log_metric("recall", recall)
    mlflow.log_metric("f1_score", f1)

    # Log the trained model artifact in MLflow 3 format
    mlflow.sklearn.log_model(sk_model=model, name="sentiment_model")
    joblib.dump(model, "sentiment_model.joblib")

    print(f"Logged run (ngram_max={args.ngram_max}, C={args.c_value}) -> Accuracy: {accuracy:.2f}, F1: {f1:.2f}")