from pathlib import Path
import joblib
import numpy as np
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import FeatureUnion, Pipeline

PROJECT_DIR = Path(__file__).resolve().parent.parent
SPLITS_DIR = PROJECT_DIR / "data" / "splits"
MODELS_DIR = PROJECT_DIR / "models"

MODELS_DIR.mkdir(parents=True, exist_ok=True)


def build_logistic_pipeline(language):
    char_features = 80000 if language == "english" else 120000
    word_ngram = (1, 2) if language == "english" else (1, 3)

    return Pipeline([
        (
            "features",
            FeatureUnion([
                (
                    "word",
                    TfidfVectorizer(
                        lowercase=True,
                        max_features=100000,
                        ngram_range=word_ngram,
                        sublinear_tf=True,
                        dtype=np.float32,
                    ),
                ),
                (
                    "char",
                    TfidfVectorizer(
                        analyzer="char_wb",
                        ngram_range=(3, 5),
                        max_features=char_features,
                        sublinear_tf=True,
                        dtype=np.float32,
                    ),
                ),
            ]),
        ),
        (
            "classifier",
            LogisticRegression(
                C=3.0,
                max_iter=1000,
                class_weight="balanced",
                random_state=42,
            ),
        ),
    ])


def train_and_evaluate(language):
    print("\n" + "=" * 60)
    print(f"Training Logistic Regression for: {language.upper()}")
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

    model = build_logistic_pipeline(language)

    print("Running 5-fold CV on training split...")
    cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring="accuracy")
    print(f"Train 5-fold CV Accuracy: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")

    print("Fitting final model on training split...")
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

    model_path = MODELS_DIR / f"{language}_logistic_regression.joblib"
    joblib.dump(model, model_path)
    print(f"\nSaved model to: {model_path}")


def main():
    print("Starting Logistic Regression training...")
    train_and_evaluate("english")
    train_and_evaluate("arabic")
    print("\nLogistic Regression training completed!")


if __name__ == "__main__":
    main()
