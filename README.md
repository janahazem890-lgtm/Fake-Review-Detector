# Fake Review Detector (English Primary + Arabic Extension)

An end-to-end Machine Learning system that detects whether a product or service review is **Fake (`1`)** or **Genuine (`0`)**. The **primary model targets English reviews (`95.36%` accuracy on `8,098` held-out test samples)**, paired with a **secondary Arabic extension** (`83.46%` accuracy on `387` held-out test samples), powered by **Support Vector Machines (`LinearSVC`)**, served through a **FastAPI** backend (`src/app.py` & `src/web_app.py`), and delivered directly in the browser via a **Chrome extension** (`extension/`) hosted live on Railway.

> **Important Note:** Every prediction shown by this project is a **probabilistic estimate**, not a final verdict. The model analyzes writing style, word n-grams, and character patterns—it cannot prove with 100% certainty whether a human wrote a review honestly.

---

## 1. How the Project Works

1. **Modular ML Pipeline (`src/`):**
   - Inspects raw English and Arabic review datasets (`inspect_data.py`).
   - Standardizes labels to `1 = Fake`, `0 = Genuine` and cleans whitespace while preserving stylistic cues (`prepare_data.py`).
   - Splits each dataset **80% Train / 20% Test** with stratification and `random_state=42` (`split_data.py`).
   - Trains three separate classifiers per language using **TF-IDF** features (`train_model.py`, `train_random_forest.py`, `train_svm.py`), plus improved Arabic feature/hyperparameter experiments (`svm_experiments/run_experiments.py` → `arabic_svm_v2.joblib`).
   - Compares models independently per language on held-out test splits (`compare_models.py`).

2. **Cloud Web App & Chrome Extension (`src/web_app.py` & `extension/`):**
   - Deployed live at `https://machine-learning-project-production-01953412.up.railway.app` (no local Python setup required for end users).
   - **Chrome Extension (Manifest V3):** Connects directly to the live Railway API via `background.js`, auto-scans reviews on **Amazon**, **Noon**, **Jumia**, and **Vezeeta Egypt** (`content.js`), and works on **any website** via right-click (**Check fake review estimate**) or toolbar popup (`popup.html`).
   - Displays a color-coded badge showing the **estimated fake probability (%)**, **risk level (Low / Medium / High)**, **top signal words**, and the **"Estimate only"** disclaimer.

---

## 2. Dataset & Zero-Leakage Split Design (`src/prepare_data.py`, `src/split_data.py`)

Before splitting, all empty reviews, conflicting-label texts, and exact duplicates are removed. Each language is trained and evaluated **completely separately**:

| Language Track | Role | Total Cleaned Rows | Train Split (80%) | Held-Out Test Split (20%) |
|---|---|---:|---:|---:|
| **English** | **Primary Model** | `40,486` | `32,388` (`16,204` fake / `16,184` genuine) | `8,098` (`4,051` fake / `4,047` genuine) |
| **Arabic (AFRD)** | **Secondary Multilingual Extension** | `1,934` | `1,547` (`870` fake / `677` genuine) | `387` (`218` fake / `169` genuine) |

### Duplicate & Leakage Audit (Train vs. Held-Out Test)
- **English:** **`0` exact text overlaps** between `english_train.csv` and `english_test.csv` (`0` duplicates inside test). Under strict punctuation/whitespace normalization, only **`1` near-duplicate row** exists out of `8,098` (`0.012%`); removing it yields the **exact same `0.9536` accuracy (`8,097/8,098`)**.
- **Arabic:** **`0` exact text overlaps** between `arabic_train.csv` and `arabic_test.csv` (`0` duplicates inside test); `3` rows differ only by outer quotes/spacing (`0.78%`), and removing them leaves accuracy virtually unchanged (`0.8333` vs `0.8346`).

---

## 3. Model Architecture & Evaluation (Reported Independently by Language)

> **Why results are reported separately (no Combined score):** English accounts for `95.4%` (`8,098 / 8,485`) of total test samples while Arabic is `4.6%` (`387 / 8,485`). Combining both into a single headline metric would hide Arabic behavior inside English volume, so every model is evaluated separately per language.

### A. Primary Track — English (`8,098` held-out test reviews)

`english_svm.joblib` combines **word n-grams `(1, 2)`** (`100k` features) and **character `char_wb` n-grams `(3, 5)`** (`80k` features) with `sublinear_tf=True` and `LinearSVC(C=1.0, class_weight="balanced")`.

#### Algorithm Comparison (English Test Set)
| Algorithm | Train 5-Fold CV Acc | Test Accuracy | Fake Precision | Fake Recall | Fake F1 |
|---|---:|---:|---:|---:|---:|
| **SVM (`LinearSVC` + word & char TF-IDF)** | **0.9482** | **0.9536** | **0.9558** | **0.9511** | **0.9535** |
| Logistic Regression (`word & char TF-IDF`) | 0.9434 | 0.9464 | 0.9516 | 0.9408 | 0.9461 |
| Random Forest (`word TF-IDF`) | — | 0.9112 | 0.9205 | 0.9003 | 0.9103 |

#### English SVM Per-Class Breakdown (`n = 8,098`)
| Class | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| **Genuine (`0`)** | 0.9513 | 0.9560 | 0.9537 | 4,047 |
| **Fake (`1`)** | 0.9558 | 0.9511 | 0.9535 | 4,051 |
| **Macro / Overall Avg** | **0.9536** | **0.9536** | **0.9536** | **8,098** |

- **Confusion Matrix (`[[TN, FP], [FN, TP]]`):** `[[3869, 178], [198, 3853]]` — balanced errors across both classes (`4.4%` false-positive rate, `4.9%` false-negative rate).
- **Learning Curve (`StratifiedKFold(shuffle=True)`):** Validation Macro F1 rises monotonically from **`~0.913`** (`20%` of train) up to **`~0.946`** (`100%` of train), confirming genuine generalization as training size grows without overfitting collapse.

---

### B. Secondary Track — Arabic (`387` held-out test reviews)

`arabic_svm_v2.joblib` (`svm_experiments/run_experiments.py`) serves as a lightweight Arabic extension using raw Arabic text (preserving diacritics/hamza/punctuation cues), **word `(1, 2)` + `char_wb (2, 5)`** TF-IDF (`min_df=1`, `max_features=80000`, `sublinear_tf=True`), and `LinearSVC(C=0.8, class_weight="balanced")`.

> **Known Scope Limitation:** Arabic performance is constrained by the **small public AFRD dataset size** (`1,547` training rows and **`n = 387` test rows**). On this scale, single-digit review differences (`3–4` samples) shift test accuracy by `~1%`, and the Arabic validation learning curve is still climbing steadily (`0.7585 → 0.8586` across 5-fold CV) rather than plateauing—indicating the primary bottleneck is Arabic training volume rather than classifier tuning.

#### Algorithm Comparison (Arabic Test Set)
| Algorithm | Test Accuracy | Fake Precision | Fake Recall | Fake F1 |
|---|---:|---:|---:|---:|
| Logistic Regression (`word & char TF-IDF`) | 0.8398 | 0.8451 | 0.8761 | 0.8604 |
| **SVM (`arabic_svm_v2`, active model)** | **0.8346** | **0.8407** | **0.8716** | **0.8559** |
| Random Forest (`word TF-IDF`) | 0.7235 | 0.8208 | 0.6514 | 0.7263 |

*(Note: `arabic_svm_v2` improved over the earlier Arabic baseline `0.8295` Acc / `0.8251` Macro F1 to **`0.8346` Acc / `0.8310` Macro F1** while performing within 2 reviews of Logistic Regression on the 387-row test set and retaining fast margin-based inference across both languages.)*

#### Arabic SVM (`arabic_svm_v2`) Per-Class Breakdown (`n = 387`)
| Class | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| **Genuine (`0`)** | 0.8261 | 0.7870 | 0.8061 | 169 |
| **Fake (`1`)** | 0.8407 | 0.8716 | 0.8559 | 218 |
| **Macro Avg** | **0.8334** | **0.8293** | **0.8310** | **387** |

- **Confusion Matrix (`[[TN, FP], [FN, TP]]`):** `[[133, 36], [28, 190]]`.

---

## 4. API Endpoints (`src/app.py` & `src/web_app.py`)

- **`GET /`** — Interactive English/Arabic web UI (`src/web_app.py`) + direct download button for the Chrome extension.
- **`GET /extension.zip`** — Packaged Chrome extension ([fake-review-detector-extension.zip](dist/fake-review-detector-extension.zip)).
- **`GET /health`** — Confirms loaded SVM models (`english_svm` & `arabic_svm_v2`).
- **`POST /predict`** — Accepts `{"review": "...", "language": "auto" | "english" | "arabic"}` (also accepts `"text"`).
  ```json
  {
    "language": "english",
    "prediction": 1,
    "label": "Fake",
    "fake_probability": 0.8812,
    "top_words": ["perfect", "great product"],
    "is_estimate": true,
    "disclaimer": "Estimate only — model predictions are probabilistic and not a final verdict."
  }
  ```
- **`POST /predict_batch`** — Evaluates up to `100` reviews in one request.
- **`GET /docs`** — Interactive FastAPI Swagger UI.

---

## 5. Project Structure

```text
Machine Learning Project/
├── data/
│   ├── raw/
│   │   ├── English/               # Raw CSV & Parquet datasets
│   │   └── Arabic/                # Raw AFRD Excel workbooks
│   ├── processed/                 # Standardized, deduplicated (text, label) CSVs
│   └── splits/                    # 80/20 stratified train & test CSVs
├── src/
│   ├── inspect_data.py            # Step 1: Inspect raw schemas & balances
│   ├── prepare_data.py            # Step 2: Standardize & deduplicate
│   ├── split_data.py              # Step 3: Stratified 80/20 split
│   ├── train_model.py             # Step 4a: TF-IDF + Logistic Regression
│   ├── train_random_forest.py     # Step 4b: TF-IDF + Random Forest
│   ├── train_svm.py               # Step 4c: TF-IDF + LinearSVC (SVM)
│   ├── compare_models.py          # Step 5: Per-language test metrics comparison
│   ├── predict_review.py          # Step 6: Interactive CLI predictor
│   ├── app.py                     # Step 7: Core FastAPI prediction API
│   └── web_app.py                 # Public Web UI + /extension.zip wrapper (Railway)
├── svm_experiments/               # Arabic SVM v2 tuning & per-language diagnostic plots
│   ├── run_experiments.py
│   └── plots/
├── extension/                     # Chrome Extension (Manifest V3, points to live Railway API)
│   ├── icons/
│   ├── manifest.json
│   ├── background.js
│   ├── content.js
│   ├── popup.html
│   └── popup.js
├── dist/
│   └── fake-review-detector-extension.zip
├── models/                        # Saved .joblib models (english_svm.joblib, arabic_svm_v2.joblib, etc.)
├── tests/
│   └── test_pipeline.py           # Automated unit & API tests
├── .env.example
├── .gitignore
├── .railwayignore
├── PRIVACY.md
├── Procfile
├── railway.toml
├── README.md
└── requirements.txt
```

---

## 6. Live Deployment & Local Commands

- **Live Public Web App & API (Railway):** `https://machine-learning-project-production-01953412.up.railway.app`
- **Run automated tests locally:**
  ```powershell
  python -m pytest -p no:cacheprovider -v
  ```
- **Load or reload the extension in Chrome:**
  - Open `chrome://extensions`, enable **Developer mode**, click **Load unpacked** (or **↻** to reload), and select `extension/` (or unzip the download from `/extension.zip`).
  - Visit **Amazon**, **Noon**, **Jumia**, or **Vezeeta Egypt** — or highlight any review anywhere and right-click → **Check fake review estimate**.
