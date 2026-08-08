"""
Baseline sentiment classifier: TF-IDF + Logistic Regression.
Fast, interpretable, strong baseline that's hard to beat on small data.
"""
import json

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline


def main():
    df = pd.read_csv("data/sentiment.csv")
    X_train, X_test, y_train, y_test = train_test_split(
        df["text"], df["label"], test_size=0.2, stratify=df["label"], random_state=42
    )

    pipe = Pipeline(
        [
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=5000)),
            ("clf", LogisticRegression(max_iter=1000)),
        ]
    )
    pipe.fit(X_train, y_train)
    preds = pipe.predict(X_test)

    acc = accuracy_score(y_test, preds)
    f1 = f1_score(y_test, preds)
    report = classification_report(y_test, preds, target_names=["negative", "positive"])
    print(report)
    print(f"Accuracy: {acc:.4f} | F1: {f1:.4f}")

    joblib.dump(pipe, "models/tfidf_logreg.joblib")
    with open("models/tfidf_metrics.json", "w") as f:
        json.dump({"accuracy": round(acc, 4), "f1": round(f1, 4)}, f, indent=2)


if __name__ == "__main__":
    main()
