from pathlib import Path
import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.pipeline import Pipeline

PROJECT_DIR = Path(__file__).resolve().parent.parent
SPLITS_DIR = PROJECT_DIR / "data" / "splits"
MODELS_DIR = PROJECT_DIR / "models"

MODELS_DIR.mkdir(parents=True, exist_ok=True)


def train_and_evaluate(language):
    print("\n" + "=" * 60)
    print(f"Training Random Forest for: {language.upper()}")
    print("=" * 60)

    train_path = SPLITS_DIR / f"{language}_train.csv"
    test_path = SPLITS_DIR / f"{language}_test.csv"

    if not train_path.exists() or not test_path.exists():
        print(f"Train/test files not found for {language}.")
        return

    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)

    X_train = train_df["text"].fillna("").astype(str)
    y_train = train_df["label"].astype(int)
    X_test = test_df["text"].fillna("").astype(str)
    y_test = test_df["label"].astype(int)

    model = Pipeline([
        (
            "tfidf",
            TfidfVectorizer(
                lowercase=True,
                max_features=50000,
                ngram_range=(1, 2),
                sublinear_tf=True,
                dtype=np.float32,
            ),
        ),
        (
            "classifier",
            RandomForestClassifier(
                n_estimators=150,
                random_state=42,
                class_weight="balanced",
                n_jobs=-1,
            ),
        ),
    ])

    print("Fitting model...")
    model.fit(X_train, y_train)

    print("Evaluating on held-out test split...")
    y_pred = model.predict(X_test)

    print("\nEvaluation metrics:")
    print(f"Accuracy:  {accuracy_score(y_test, y_pred):.4f}")
    print(f"Precision: {precision_score(y_test, y_pred, zero_division=0):.4f}")
    print(f"Recall:    {recall_score(y_test, y_pred, zero_division=0):.4f}")
    print(f"F1-score:  {f1_score(y_test, y_pred, zero_division=0):.4f}")

    print("\nClassification report:")
    print(classification_report(
        y_test,
        y_pred,
        target_names=["Genuine (0)", "Fake (1)"],
        zero_division=0,
    ))

    print("Confusion matrix:")
    print(confusion_matrix(y_test, y_pred))

    model_path = MODELS_DIR / f"{language}_random_forest.joblib"
    joblib.dump(model, model_path)
    print(f"\nSaved model to: {model_path}")


def main():
    print("Starting Random Forest training...")
    train_and_evaluate("english")
    train_and_evaluate("arabic")
    print("\nRandom Forest training completed!")


if __name__ == "__main__":
    main()
