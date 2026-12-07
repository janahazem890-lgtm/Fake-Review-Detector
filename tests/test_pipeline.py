"""Unit and integration tests for merged pipeline, SVM API server, and extension."""

import json
from pathlib import Path

from fastapi.testclient import TestClient
import pandas as pd

from src.app import app
from src.prepare_data import clean_text, normalize_label


ROOT_DIR = Path(__file__).resolve().parent.parent


def test_prepare_helpers() -> None:
    assert normalize_label("CG") == 1
    assert normalize_label("Fake") == 1
    assert normalize_label("OR") == 0
    assert normalize_label("Truthful") == 0
    assert normalize_label("unknown") is None
    assert clean_text("  Great   product!!  \n ") == "Great product!!"


def test_train_test_splits_disjoint_and_stratified() -> None:
    for lang in ["english", "arabic"]:
        train_df = pd.read_csv(ROOT_DIR / "data" / "splits" / f"{lang}_train.csv")
        test_df = pd.read_csv(ROOT_DIR / "data" / "splits" / f"{lang}_test.csv")
        assert list(train_df.columns) == ["text", "label"]
        assert list(test_df.columns) == ["text", "label"]
        assert set(train_df["label"].unique()) == {0, 1}
        assert set(test_df["label"].unique()) == {0, 1}
        assert set(train_df["text"]).isdisjoint(set(test_df["text"]))
        ratio = len(test_df) / (len(train_df) + len(test_df))
        assert 0.19 <= ratio <= 0.21


def test_app_endpoints() -> None:
    with TestClient(app) as client:
        root = client.get("/")
        assert root.status_code == 200
        assert "running" in root.json()["message"].lower()

        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["status"] == "ok"

        en_res = client.post(
            "/predict",
            json={"language": "english", "review": "Great quality and fast shipping, works well."},
        )
        assert en_res.status_code == 200
        en_body = en_res.json()
        assert en_body["language"] == "english"
        assert en_body["prediction"] in {0, 1}
        assert en_body["label"] in {"Fake", "Genuine"}
        assert 0.0 <= en_body["fake_probability"] <= 1.0
        assert en_body["is_estimate"] is True

        ar_res = client.post(
            "/predict",
            json={"review": "المنتج ممتاز والتوصيل سريع جدا"},
        )
        assert ar_res.status_code == 200
        ar_body = ar_res.json()
        assert ar_body["language"] == "arabic"
        assert 0.0 <= ar_body["fake_probability"] <= 1.0

        batch_res = client.post(
            "/predict_batch",
            json={"texts": ["Broke after two days.", "Perfect product perfect price!"]},
        )
        assert batch_res.status_code == 200
        assert len(batch_res.json()["results"]) == 2


def test_extension_files_valid() -> None:
    ext_dir = ROOT_DIR / "extension"
    manifest = json.loads((ext_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["manifest_version"] == 3
    assert manifest["background"]["service_worker"] == "background.js"
    for fname in ["background.js", "content.js", "popup.html", "popup.js"]:
        assert (ext_dir / fname).exists()
    matches = manifest["content_scripts"][0]["matches"]
    assert any("amazon" in m for m in matches)
    assert any("noon" in m for m in matches)
    assert any("vezeeta" in m for m in matches)
