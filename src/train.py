"""
Trains 3 models on TF-IDF features, compares them, and saves the best one.

Usage:
    python src/train.py                         # uses data/sample_reviews.csv
    python src/train.py data/amazon_reviews.csv # uses the full dataset
"""
import json
import sys
from pathlib import Path

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

sys.path.insert(0, str(Path(__file__).parent))
from preprocess import load_dataset  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
DATA = sys.argv[1] if len(sys.argv) > 1 else ROOT / "data" / "sample_reviews.csv"
MODEL_DIR = ROOT / "models"
MODEL_DIR.mkdir(exist_ok=True)

def main():
    df = load_dataset(DATA)
    print(f"Loaded {len(df)} labelled reviews from {DATA}")
    print(df["label"].value_counts().rename({1: "positive", 0: "negative"}).to_string(), "\n")

    X_train, X_test, y_train, y_test = train_test_split(
        df["clean_text"], df["label"], test_size=0.2, random_state=42, stratify=df["label"]
    )

    candidates = {
        "naive_bayes": MultinomialNB(),
        "logistic_regression": LogisticRegression(max_iter=1000),
        "linear_svm": LinearSVC(),
    }

    results = {}
    best_name, best_pipe, best_f1 = None, None, -1.0
    for name, clf in candidates.items():
        pipe = Pipeline([
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=1, max_features=20000)),
            ("clf", clf),
        ])
        pipe.fit(X_train, y_train)
        preds = pipe.predict(X_test)
        acc = accuracy_score(y_test, preds)
        f1 = f1_score(y_test, preds)
        results[name] = {"accuracy": round(acc, 4), "f1": round(f1, 4)}
        print(f"{name:22s} accuracy={acc:.3f}  f1={f1:.3f}")
        if f1 > best_f1:
            best_name, best_pipe, best_f1 = name, pipe, f1

    print(f"\nBest model: {best_name}\n")
    print(classification_report(y_test, best_pipe.predict(X_test),
                                target_names=["negative", "positive"]))

    joblib.dump(best_pipe, MODEL_DIR / "sentiment_model.joblib")
    with open(MODEL_DIR / "metrics.json", "w") as f:
        json.dump({"best_model": best_name, "results": results,
                   "train_size": len(X_train), "test_size": len(X_test)}, f, indent=2)
    print(f"Saved model to {MODEL_DIR / 'sentiment_model.joblib'}")

if __name__ == "__main__":
    main()
