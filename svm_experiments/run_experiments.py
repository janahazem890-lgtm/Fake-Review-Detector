"""SVM improvement experiments (Arabic preprocessing, TF-IDF features, CV tuning, combined vs routed)."""

from pathlib import Path
import re
import unicodedata

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, learning_curve
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC, SVC


ROOT_DIR = Path(__file__).resolve().parent.parent
SPLITS_DIR = ROOT_DIR / "data" / "splits"
MODELS_DIR = ROOT_DIR / "models"
OUT_DIR = ROOT_DIR / "svm_experiments"
PLOTS_DIR = OUT_DIR / "plots"

URL_RE = re.compile(r"(https?://\S+|www\.\S+)", flags=re.IGNORECASE)
AR_DIAC_RE = re.compile(r"[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED\u0640]")
AR_PUNCT_RE = re.compile(r"[^\u0621-\u064A0-9\u0660-\u0669\s]+")
WS_RE = re.compile(r"\s+")
AR_CHAR_RE = re.compile(r"[\u0600-\u06FF]")


def clean_arabic_v2(text: str) -> str:
    """Normalize alef/yaa/taa marbuta, remove diacritics & tatweel, clean URLs & punctuation."""
    if not isinstance(text, str):
        return ""
    s = unicodedata.normalize("NFKC", text)
    s = URL_RE.sub(" ", s)
    s = AR_DIAC_RE.sub("", s)
    s = (
        s.replace("أ", "ا")
        .replace("إ", "ا")
        .replace("آ", "ا")
        .replace("ة", "ه")
        .replace("ى", "ي")
    )
    s = AR_PUNCT_RE.sub(" ", s)
    return WS_RE.sub(" ", s).strip()


def metrics_dict(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    return {
        "acc": float(accuracy_score(y_true, y_pred)),
        "prec": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "rec": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
    }


def eval_split(en_model, ar_model, en_te: pd.DataFrame, ar_te: pd.DataFrame, ar_preprocess=None) -> dict:
    X_en = en_te["text"].fillna("").astype(str)
    y_en = en_te["label"].astype(int).to_numpy()
    p_en = en_model.predict(X_en)

    X_ar = ar_te["text"].fillna("").astype(str)
    if ar_preprocess is not None:
        X_ar = X_ar.map(ar_preprocess)
    y_ar = ar_te["label"].astype(int).to_numpy()
    p_ar = ar_model.predict(X_ar)

    y_comb = np.concatenate([y_en, y_ar])
    p_comb = np.concatenate([p_en, p_ar])

    return {
        "English": metrics_dict(y_en, p_en),
        "Arabic": metrics_dict(y_ar, p_ar),
        "Combined": metrics_dict(y_comb, p_comb),
        "preds": (y_en, p_en, y_ar, p_ar, y_comb, p_comb),
    }


def main() -> None:
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    en_tr = pd.read_csv(SPLITS_DIR / "english_train.csv")
    ar_tr = pd.read_csv(SPLITS_DIR / "arabic_train.csv")
    en_te = pd.read_csv(SPLITS_DIR / "english_test.csv")
    ar_te = pd.read_csv(SPLITS_DIR / "arabic_test.csv")

    en_orig = joblib.load(MODELS_DIR / "english_svm.joblib")
    ar_orig = joblib.load(MODELS_DIR / "arabic_svm.joblib")

    X_ar_raw = ar_tr["text"].fillna("").astype(str)
    X_ar_clean = X_ar_raw.map(clean_arabic_v2)
    y_ar_tr = ar_tr["label"].astype(int).to_numpy()
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    results_rows = []

    # 0. Original baseline
    res_orig = eval_split(en_orig, ar_orig, en_te, ar_te)
    results_rows.append(("0. Original (Separate EN + AR)", res_orig))

    # 1. Step 1: Arabic preprocessing only (same features & C=0.8 as original Arabic SVM)
    pipe_step1 = Pipeline([
        ("features", FeatureUnion([
            ("word", TfidfVectorizer(lowercase=True, max_features=120000, ngram_range=(1, 3), sublinear_tf=True, dtype=np.float32)),
            ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), max_features=120000, sublinear_tf=True, dtype=np.float32)),
        ])),
        ("svm", LinearSVC(C=0.8, class_weight="balanced", random_state=42)),
    ])
    pipe_step1.fit(X_ar_clean, y_ar_tr)
    res_step1 = eval_split(en_orig, pipe_step1, en_te, ar_te, ar_preprocess=clean_arabic_v2)
    results_rows.append(("1. AR Preprocess (norm+strip)", res_step1))

    # 2. Step 2: Feature tuning on 5-fold CV (raw vs clean Arabic; word(1,2) + char(2,5), min_df, max_features)
    print("\n=== Step 2: Arabic Feature Tuning (5-fold Train CV) ===")
    feat_candidates = []
    for prep_name, X_src, prep_fn in [("raw", X_ar_raw, None), ("clean", X_ar_clean, clean_arabic_v2)]:
        for min_df in [1, 2]:
            for char_ng in [(2, 5), (3, 5)]:
                for max_f in [80000, 150000]:
                    p = Pipeline([
                        ("features", FeatureUnion([
                            ("word", TfidfVectorizer(lowercase=True, ngram_range=(1, 2), min_df=min_df, max_features=max_f, sublinear_tf=True, dtype=np.float32)),
                            ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=char_ng, min_df=min_df, max_features=max_f, sublinear_tf=True, dtype=np.float32)),
                        ])),
                        ("svm", LinearSVC(C=0.8, class_weight="balanced", random_state=42)),
                    ])
                    scores = []
                    for tr_i, va_i in cv.split(X_src, y_ar_tr):
                        p.fit(X_src.iloc[tr_i], y_ar_tr[tr_i])
                        scores.append(f1_score(y_ar_tr[va_i], p.predict(X_src.iloc[va_i]), average="macro"))
                    cv_f1 = float(np.mean(scores))
                    feat_candidates.append((cv_f1, prep_name, prep_fn, min_df, char_ng, max_f, X_src))
    feat_candidates.sort(reverse=True, key=lambda x: x[0])
    best_cv_f1, b_prep_name, b_prep_fn, b_min_df, b_char_ng, b_max_f, b_X_ar = feat_candidates[0]
    print(f"Best Step 2 CV Macro F1={best_cv_f1:.4f} | prep={b_prep_name}, min_df={b_min_df}, char={b_char_ng}, max_features={b_max_f}")

    pipe_step2 = Pipeline([
        ("features", FeatureUnion([
            ("word", TfidfVectorizer(lowercase=True, ngram_range=(1, 2), min_df=b_min_df, max_features=b_max_f, sublinear_tf=True, dtype=np.float32)),
            ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=b_char_ng, min_df=b_min_df, max_features=b_max_f, sublinear_tf=True, dtype=np.float32)),
        ])),
        ("svm", LinearSVC(C=0.8, class_weight="balanced", random_state=42)),
    ])
    pipe_step2.fit(b_X_ar, y_ar_tr)
    res_step2 = eval_split(en_orig, pipe_step2, en_te, ar_te, ar_preprocess=b_prep_fn)
    results_rows.append((f"2. Better Features ({b_prep_name},c{b_char_ng[0]}{b_char_ng[1]},m{b_min_df})", res_step2))

    # 3. Step 3: GridSearchCV tuning on C, kernel (linear vs rbf), class_weight='balanced'
    print("\n=== Step 3: SVM GridSearchCV (5-fold Train CV) ===")
    base_union = FeatureUnion([
        ("word", TfidfVectorizer(lowercase=True, ngram_range=(1, 2), min_df=b_min_df, max_features=b_max_f, sublinear_tf=True, dtype=np.float32)),
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=b_char_ng, min_df=b_min_df, max_features=b_max_f, sublinear_tf=True, dtype=np.float32)),
    ])
    grid_pipe = Pipeline([("features", base_union), ("svm", SVC(class_weight="balanced", random_state=42))])
    param_grid = [
        {"svm__kernel": ["linear"], "svm__C": [0.1, 0.25, 0.5, 0.8, 1.0, 2.0]},
        {"svm__kernel": ["rbf"], "svm__C": [0.5, 1.0, 2.0, 4.0], "svm__gamma": ["scale"]},
    ]
    gs = GridSearchCV(grid_pipe, param_grid=param_grid, cv=cv, scoring="f1_macro", n_jobs=-1, refit=True)
    gs.fit(b_X_ar, y_ar_tr)
    print(f"Best Step 3 GridSearchCV Macro F1={gs.best_score_:.4f} | params={gs.best_params_}")
    ar_best_tuned = gs.best_estimator_
    res_step3 = eval_split(en_orig, ar_best_tuned, en_te, ar_te, ar_preprocess=b_prep_fn)
    results_rows.append((f"3. Tuned SVM ({gs.best_params_['svm__kernel']}, C={gs.best_params_['svm__C']})", res_step3))

    # 4. Step 4: One combined model vs Separate language-routed models
    print("\n=== Step 4: Combined Single Model vs Separate Routed ===")
    X_comb_tr = pd.concat([
        en_tr["text"].fillna("").astype(str),
        b_X_ar,
    ], ignore_index=True)
    y_comb_tr = np.concatenate([en_tr["label"].astype(int).to_numpy(), y_ar_tr])
    comb_pipe = Pipeline([
        ("features", FeatureUnion([
            ("word", TfidfVectorizer(lowercase=True, ngram_range=(1, 2), max_features=120000, sublinear_tf=True, dtype=np.float32)),
            ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), max_features=100000, sublinear_tf=True, dtype=np.float32)),
        ])),
        ("svm", LinearSVC(C=1.0, class_weight="balanced", random_state=42)),
    ])
    comb_pipe.fit(X_comb_tr, y_comb_tr)
    res_step4 = eval_split(comb_pipe, comb_pipe, en_te, ar_te, ar_preprocess=b_prep_fn)
    results_rows.append(("4. One Combined Model", res_step4))

    # Print unified comparison table
    print("\n=== UNIFIED COMPARISON TABLE ===")
    print(f"{'Experiment':<44}{'Split':<10}{'Acc':>8}{'MacPrec':>9}{'MacRec':>9}{'MacF1':>9}")
    print("-" * 89)
    for exp_name, res in results_rows:
        for split_name in ["English", "Arabic", "Combined"]:
            m = res[split_name]
            print(f"{exp_name:<44}{split_name:<10}{m['acc']:>8.4f}{m['prec']:>9.4f}{m['rec']:>9.4f}{m['f1']:>9.4f}")
        print("-" * 89)

    # Check acceptance rule: beats original Arabic macro F1 (0.8251) without hurting English by > 0.01
    orig_ar_f1 = res_orig["Arabic"]["f1"]
    orig_en_f1 = res_orig["English"]["f1"]
    routed_candidates = [
        ("step1", res_step1, en_orig, pipe_step1, clean_arabic_v2),
        ("step2", res_step2, en_orig, pipe_step2, b_prep_fn),
        ("step3", res_step3, en_orig, ar_best_tuned, b_prep_fn),
        ("step4", res_step4, comb_pipe, comb_pipe, b_prep_fn),
    ]
    best_tag, best_res, best_en_m, best_ar_m, best_prep = max(
        routed_candidates,
        key=lambda item: item[1]["Arabic"]["f1"] if item[1]["English"]["f1"] >= orig_en_f1 - 0.01 else -1.0,
    )
    beats_orig = (best_res["Arabic"]["f1"] > orig_ar_f1) and (best_res["English"]["f1"] >= orig_en_f1 - 0.01)
    print(
        f"\nBest candidate: {best_tag} | Arabic Macro F1={best_res['Arabic']['f1']:.4f} (orig={orig_ar_f1:.4f}) "
        f"| English Macro F1={best_res['English']['f1']:.4f} (orig={orig_en_f1:.4f}) | Keep new model={beats_orig}"
    )

    if beats_orig:
        out_model = MODELS_DIR / "arabic_svm_v2.joblib"
        joblib.dump(best_ar_m, out_model)
        print(f"[SAVED] New best Arabic model -> {out_model}")
    else:
        print("[KEPT ORIGINAL] No candidate clearly beat original without English regression.")

    # Re-plot confusion matrices & learning curve for the winning setup
    win_res = best_res if beats_orig else res_orig
    win_ar_m = best_ar_m if beats_orig else ar_orig
    win_X_ar = b_X_ar if beats_orig else X_ar_raw
    y_en, p_en, y_ar, p_ar, y_comb, p_comb = win_res["preds"]

    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.2))
    for ax, y_t, y_p, title in [
        (axes[0], y_en, p_en, f"English Primary (n={len(y_en)})"),
        (axes[1], y_ar, p_ar, f"Arabic Secondary (n={len(y_ar)})"),
    ]:
        cm = confusion_matrix(y_t, y_p)
        ax.imshow(cm, cmap="Blues")
        ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
        ax.set_xticklabels(["Pred Gen (0)", "Pred Fake (1)"])
        ax.set_yticklabels(["True Gen (0)", "True Fake (1)"])
        ax.set_title(title)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                        color="white" if cm[i, j] > cm.max()/2 else "black", fontsize=12, fontweight="bold")
    fig.suptitle(f"Best Model Confusion Matrices ({best_tag if beats_orig else 'original'})", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "best_confusion_matrices.png", dpi=150)
    plt.close(fig)

    # Learning curve for best Arabic model vs English
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5), sharey=True)
    for ax, (title, X_d, y_d, mdl) in zip(axes, [
        (f"English SVM (n={len(en_tr)})", en_tr["text"].fillna("").astype(str), en_tr["label"].astype(int).to_numpy(), en_orig),
        (f"Best Arabic SVM ({best_tag if beats_orig else 'original'}, n={len(ar_tr)})", win_X_ar, y_ar_tr, win_ar_m),
    ]):
        sizes, tr_sc, va_sc = learning_curve(
            mdl, X_d, y_d, train_sizes=np.linspace(0.2, 1.0, 4),
            cv=StratifiedKFold(n_splits=3, shuffle=True, random_state=42),
            scoring="f1_macro", n_jobs=1,
        )
        ax.plot(sizes, tr_sc.mean(axis=1), "o-", color="#2563eb", label="Train Macro F1")
        ax.plot(sizes, va_sc.mean(axis=1), "o-", color="#dc2626", label="CV Val Macro F1")
        ax.set_title(title)
        ax.set_xlabel("Training Examples")
        ax.set_ylim(0.75, 1.02)
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.legend(loc="lower right")
    axes[0].set_ylabel("Macro F1-score")
    fig.suptitle("Best Model Learning Curves", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "best_learning_curves.png", dpi=150)
    plt.close(fig)
    print("[PLOTS SAVED]", PLOTS_DIR)


if __name__ == "__main__":
    main()
