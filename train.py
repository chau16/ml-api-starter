import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

# 1. Load the CSV into a pandas DataFrame (like an Excel table in Python)
df = pd.read_csv("reviews.csv")

# Remove any empty rows just in case
df = df.dropna()

print(f"Loaded {len(df)} rows")
print(df["label"].value_counts(), "\n")

# 2. Separate inputs (X) and correct answers (y)
X = df["text"]
y = df["label"]

# 3. Split: 80% for training, 20% held back for testing
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y,
)

# 4. Build and train the model ONLY on the training set
model = Pipeline([
    ("vectorizer", TfidfVectorizer()),
    ("classifier", LogisticRegression()),
])
model.fit(X_train, y_train)

# 5. Test the model on the unseen 20% test set
y_pred = model.predict(X_test)

# 6. Measure performance
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, pos_label="positive", zero_division=0)
recall = recall_score(y_test, y_pred, pos_label="positive", zero_division=0)

print(f"Accuracy:  {accuracy:.2f}")
print(f"Precision: {precision:.2f}")
print(f"Recall:    {recall:.2f}\n")
print("Detailed Report:")
print(classification_report(y_test, y_pred, zero_division=0))

# 7. Save the trained model
joblib.dump(model, "sentiment_model.joblib")
print("Saved updated model to sentiment_model.joblib!")