from contextlib import asynccontextmanager
import math
from pathlib import Path
import re
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import joblib
import numpy as np
from pydantic import BaseModel

ROOT_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT_DIR / "models"
ARABIC_CHAR_RE = re.compile(r"[\u0600-\u06FF]")
DISCLAIMER = "Estimate only — model predictions are probabilistic and not a final verdict."

models: dict = {}


def load_models() -> None:
    if not models:
        models["english"] = joblib.load(MODELS_DIR / "english_svm.joblib")
        models["arabic"] = joblib.load(MODELS_DIR / "arabic_svm_v2.joblib")


@asynccontextmanager
async def lifespan(_app: FastAPI):
    load_models()
    yield


app = FastAPI(
    title="Fake Review Detector API",
    description="SVM-powered Fake Review Detector for English and Arabic reviews.",
    version="2.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class PredictRequest(BaseModel):
    review: str | None = None
    text: str | None = None
    language: str = "auto"


class BatchPredictRequest(BaseModel):
    reviews: list[str] | None = None
    texts: list[str] | None = None
    language: str = "auto"


def resolve_language(review_text: str, requested: str) -> Literal["english", "arabic"]:
    req = (requested or "auto").strip().lower()
    if req in {"english", "en"}:
        return "english"
    if req in {"arabic", "ar"}:
        return "arabic"
    if req == "auto":
        return "arabic" if ARABIC_CHAR_RE.search(review_text) else "english"
    raise HTTPException(status_code=400, detail="Language must be 'english', 'arabic', or 'auto'")


def margin_to_probability(margin: float) -> float:
    clamped = max(-20.0, min(20.0, float(margin)))
    return 1.0 / (1.0 + math.exp(-clamped))


def extract_top_words(pipeline, review_text: str, prediction: int, top_k: int = 5) -> list[str]:
    if "features" not in pipeline.named_steps or "svm" not in pipeline.named_steps:
        return []
    word_vec = pipeline.named_steps["features"].transformer_list[0][1]
    svm = pipeline.named_steps["svm"]
    vec = word_vec.transform([review_text])
    if vec.nnz == 0:
        return []
    feature_names = word_vec.get_feature_names_out()
    coefs = svm.coef_[0]
    contribs = vec.data * coefs[vec.indices]
    order = np.argsort(-contribs) if prediction == 1 else np.argsort(contribs)
    return [str(feature_names[vec.indices[idx]]) for idx in order[:top_k]]


def predict_single(review_text: str, requested_language: str) -> dict:
    load_models()
    lang = resolve_language(review_text, requested_language)
    model = models[lang]
    margin = float(model.decision_function([review_text])[0])
    prediction = 1 if margin >= 0.0 else 0
    fake_prob = round(margin_to_probability(margin), 4)
    label = "Fake" if prediction == 1 else "Genuine"
    top_words = extract_top_words(model, review_text, prediction)

    return {
        "language": lang,
        "prediction": prediction,
        "label": label,
        "fake_probability": fake_prob,
        "top_words": top_words,
        "is_estimate": True,
        "disclaimer": DISCLAIMER,
    }


@app.get("/")
def home() -> dict:
    return {"message": "Fake Review Detector API is running"}


@app.get("/health")
def health() -> dict:
    load_models()
    return {
        "status": "ok",
        "algorithm": "SVM (TF-IDF word + char)",
        "languages": sorted(models.keys()),
    }


@app.post("/predict")
def predict(req: PredictRequest) -> dict:
    review_text = (req.review if req.review is not None else req.text or "").strip()
    if not review_text:
        raise HTTPException(status_code=400, detail="Review text cannot be empty")
    return predict_single(review_text, req.language)


@app.post("/predict_batch")
def predict_batch(req: BatchPredictRequest) -> dict:
    items = req.reviews if req.reviews is not None else (req.texts or [])
    if not items or len(items) > 100:
        raise HTTPException(status_code=400, detail="Provide between 1 and 100 reviews")
    results = [predict_single(item.strip(), req.language) for item in items if item and item.strip()]
    return {"results": results, "is_estimate": True, "disclaimer": DISCLAIMER}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("src.app:app", host="127.0.0.1", port=5000, reload=False)
