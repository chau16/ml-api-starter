import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

# 1. Training Data (Examples + Correct Answers)
texts = [
    "I love this product, it is awesome",
    "Great service and very fast delivery",
    "Works smoothly and looks fantastic",
    "Best app I have used this year",
    "Really happy with the quality",
    "Super helpful and easy to use",
    "Amazing experience, highly recommend",
    "Very good performance and clean design",
    "Terrible experience, completely broken",
    "Very slow and crashes all the time",
    "I hate this, total waste of money",
    "Poor quality and awful support",
    "Worst update ever, nothing works",
    "Disappointed and frustrated with it",
    "Bad design and way too confusing",
    "Not good at all, do not buy"
]
labels = [
    "positive", "positive", "positive", "positive",
    "positive", "positive", "positive", "positive",
    "negative", "negative", "negative", "negative",
    "negative", "negative", "negative", "negative"
]

# 2. Build the ML Pipeline (convert text to numbers -> learn patterns)
model = Pipeline([
    ("vectorizer", TfidfVectorizer()),
    ("classifier", LogisticRegression())
])

# 3. Train the model
model.fit(texts, labels)

# 4. Save the Trained Model to a file
joblib.dump(model, "sentiment_model.joblib")
print("Model trained and saved as sentiment_model.joblib!")