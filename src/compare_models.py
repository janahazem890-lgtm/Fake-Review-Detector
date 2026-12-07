import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
)

ROOT_DIR = Path(__file__).resolve().parent.parent
SPLITS_DIR = ROOT_DIR / "data" / "splits"
MODELS_DIR = ROOT_DIR / "models"

MODELS = {
    "Logistic Regression": {
        "english": "english_logistic_regression.joblib",
        "arabic": "arabic_logistic_regression.joblib",
    },
    "Random Forest": {
        "english": "english_random_forest.joblib",
        "arabic": "arabic_random_forest.joblib",
    },
    "SVM": {
        "english": "english_svm.joblib",
        "arabic": "arabic_svm_v2.joblib",
    },
}


def compare_language(language):
    test_path = SPLITS_DIR / f"{language}_test.csv"
    test_df = pd.read_csv(test_path)

    X_test = test_df["text"].fillna("").astype(str)
    y_test = test_df["label"].astype(int)

    print("\n" + "=" * 70)
    print(f"MODEL COMPARISON: {language.upper()} (test rows={len(test_df)})")
    print("=" * 70)
    print(
        f"{'Model':<25}"
        f"{'Accuracy':>12}"
        f"{'Precision':>12}"
        f"{'Recall':>12}"
        f"{'F1-score':>12}"
    )
    print("-" * 73)

    lang_results = []
    for model_name, files in MODELS.items():
        model_path = MODELS_DIR / files[language]
        if not model_path.exists():
            print(f"Model file not found: {model_path}")
            continue

        model = joblib.load(model_path)
        predictions = model.predict(X_test)

        accuracy = float(accuracy_score(y_test, predictions))
        precision = float(precision_score(y_test, predictions, zero_division=0))
        recall = float(recall_score(y_test, predictions, zero_division=0))
        f1 = float(f1_score(y_test, predictions, zero_division=0))

        print(
            f"{model_name:<25}"
            f"{accuracy:>12.4f}"
            f"{precision:>12.4f}"
            f"{recall:>12.4f}"
            f"{f1:>12.4f}"
        )
        lang_results.append({
            "model": model_name,
            "test_rows": int(len(test_df)),
            "accuracy": round(accuracy, 4),
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
        })

    return lang_results


def main():
    print("Comparing trained models...")
    all_results = {
        "english": compare_language("english"),
        "arabic": compare_language("arabic"),
    }
    out_path = MODELS_DIR / "comparison_results.json"
    out_path.write_text(json.dumps(all_results, indent=2), encoding="utf-8")
    print(f"\nSaved comparison results to: {out_path}")
    print("Model comparison completed!")


if __name__ == "__main__":
    main()
