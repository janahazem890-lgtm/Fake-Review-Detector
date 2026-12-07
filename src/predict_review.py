from pathlib import Path
import math
import joblib
import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT_DIR / "models"


def score_to_probability(margin: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, margin))))


def extract_top_words(model, review_text: str, prediction: int, top_k: int = 5) -> list[str]:
    if "features" not in model.named_steps or "svm" not in model.named_steps:
        return []
    word_vec = model.named_steps["features"].transformer_list[0][1]
    svm = model.named_steps["svm"]
    vec = word_vec.transform([review_text])
    if vec.nnz == 0:
        return []
    names = word_vec.get_feature_names_out()
    coefs = svm.coef_[0]
    contribs = vec.data * coefs[vec.indices]
    order = np.argsort(-contribs) if prediction == 1 else np.argsort(contribs)
    return [str(names[vec.indices[i]]) for i in order[:top_k]]


def predict_review():
    print("Fake Review Detector (SVM)")
    print("-" * 30)

    language = input("Choose language (english / arabic): ").strip().lower()
    if language not in ["english", "arabic"]:
        print("Invalid language. Please enter english or arabic.")
        return

    model_filename = "arabic_svm_v2.joblib" if language == "arabic" else "english_svm.joblib"
    model_path = MODELS_DIR / model_filename
    if not model_path.exists():
        print(f"Model file not found: {model_path}")
        return

    review_text = input("Enter the review: ").strip()
    if not review_text:
        print("Review text cannot be empty.")
        return

    model = joblib.load(model_path)
    margin = float(model.decision_function([review_text])[0])
    prediction = 1 if margin >= 0.0 else 0
    prob = score_to_probability(margin)
    top_words = extract_top_words(model, review_text, prediction)

    print("\nPrediction (estimate only, not a final verdict):")
    print("Result:          ", "Fake Review" if prediction == 1 else "Genuine Review")
    print(f"Fake probability: {prob:.2%}")
    print("Top signals:     ", ", ".join(top_words) if top_words else "none")


if __name__ == "__main__":
    predict_review()
