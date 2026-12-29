"""Phase 4 — Module 3: Feature Extraction & Model Building (Option A: ML).

Trains pure scikit-learn pipelines (TF-IDF unigrams+bigrams -> simple ML model)
strictly on data/splits/train.csv, compares candidate configurations on
data/splits/val.csv (leaving data/splits/test.csv untouched for Module 4), and
saves:
  - models/sentiment_pipeline.joblib  (pickle-safe, zero custom callables)
  - models/model_metadata.json
  - outputs/m3_model_comparison.json
"""

from __future__ import annotations

import inspect
import json
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, log_loss, precision_score, recall_score
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    LABEL_ORDER,
    MODEL_META_PATH,
    MODEL_PATH,
    OUTPUTS_DIR,
    RANDOM_STATE,
    TRAIN_PATH,
    VAL_PATH,
    ensure_dirs,
)
from src.preprocessing import clean_text

TFIDF_PARAMS: Dict[str, Any] = {
    "ngram_range": (1, 2),
    "max_features": 15000,
    "min_df": 2,
    "sublinear_tf": True,
}


def _load_split(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, encoding="utf-8", dtype={"record_id": str})
    df["text"] = df["text"].astype(object).fillna("").astype(str)
    df["label"] = df["label"].astype(object).fillna("").astype(str).str.strip().str.lower()
    return df


def _build_pipeline(estimator: Any) -> Pipeline:
    """Create a pure scikit-learn Pipeline (no custom Python callables)."""
    return Pipeline(
        [
            ("tfidf", TfidfVectorizer(**TFIDF_PARAMS)),
            ("clf", estimator),
        ]
    )


def _evaluate_model(
    pipe: Pipeline,
    X_train: List[str],
    y_train: np.ndarray,
    X_val: List[str],
    y_val: np.ndarray,
    name: str,
    model_family: str,
    hyperparams: Dict[str, Any],
    deployable: bool,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    pipe.fit(X_train, y_train)
    train_time_s = time.perf_counter() - t0

    train_pred = pipe.predict(X_train)
    val_pred = pipe.predict(X_val)

    train_acc = float(accuracy_score(y_train, train_pred))
    val_acc = float(accuracy_score(y_val, val_pred))
    val_macro_p = float(precision_score(y_val, val_pred, average="macro", zero_division=0))
    val_macro_r = float(recall_score(y_val, val_pred, average="macro", zero_division=0))
    val_macro_f1 = float(f1_score(y_val, val_pred, average="macro", zero_division=0))
    val_weighted_f1 = float(f1_score(y_val, val_pred, average="weighted", zero_division=0))

    val_logloss: float | None = None
    if hasattr(pipe.named_steps["clf"], "predict_proba"):
        val_probs = pipe.predict_proba(X_val)
        classes = list(pipe.named_steps["clf"].classes_)
        val_logloss = round(float(log_loss(y_val, val_probs, labels=classes)), 4)

    selection_score = 0.5 * val_acc + 0.5 * val_macro_f1
    vocab_size = int(len(pipe.named_steps["tfidf"].vocabulary_))
    per_class_f1 = {
        lbl: round(
            float(f1_score(y_val, val_pred, labels=[lbl], average="macro", zero_division=0)), 4
        )
        for lbl in LABEL_ORDER
    }

    return {
        "name": name,
        "model_family": model_family,
        "deployable_candidate": deployable,
        "supports_probabilities": val_logloss is not None,
        "hyperparams": hyperparams,
        "tfidf_vocab_size": vocab_size,
        "train_time_s": round(train_time_s, 4),
        "train_accuracy": round(train_acc, 4),
        "val_accuracy": round(val_acc, 4),
        "train_val_acc_gap": round(train_acc - val_acc, 4),
        "val_macro_precision": round(val_macro_p, 4),
        "val_macro_recall": round(val_macro_r, 4),
        "val_macro_f1": round(val_macro_f1, 4),
        "val_weighted_f1": round(val_weighted_f1, 4),
        "val_log_loss": val_logloss,
        "val_per_class_f1": per_class_f1,
        "selection_score_acc_macro_f1_avg": round(selection_score, 4),
    }


def _extract_top_ngrams(pipe: Pipeline, top_k: int = 10) -> Dict[str, List[Dict[str, Any]]]:
    """Extract top positive-weight TF-IDF n-grams per class from LogisticRegression."""
    vectorizer: TfidfVectorizer = pipe.named_steps["tfidf"]
    clf: LogisticRegression = pipe.named_steps["clf"]
    feature_names = np.asarray(vectorizer.get_feature_names_out())
    classes = [str(c) for c in clf.classes_]
    coefs = clf.coef_

    top_ngrams: Dict[str, List[Dict[str, Any]]] = {}
    for idx, cls_name in enumerate(classes):
        weights = coefs[idx]
        best_idx = np.argsort(weights)[::-1][:top_k]
        top_ngrams[cls_name] = [
            {"term": str(feature_names[j]), "coef": round(float(weights[j]), 4)}
            for j in best_idx
        ]
    return top_ngrams


def _make_logreg(c_val: float, class_weight: str | None) -> tuple[Dict[str, Any], LogisticRegression]:
    """Build LogisticRegression using alpha=1/C on sklearn 1.10+ and C on older versions."""
    params: Dict[str, Any] = {
        "class_weight": class_weight,
        "max_iter": 1000,
        "random_state": RANDOM_STATE,
    }
    if "alpha" in inspect.signature(LogisticRegression.__init__).parameters:
        params["alpha"] = 1.0 / c_val
    else:
        params["C"] = c_val
    return params, LogisticRegression(**params)


def _build_module3_note(
    best_entry: Dict[str, Any], vocab_size: int, train_rows: int, val_rows: int
) -> List[str]:
    """Draft a strictly 7-line Module 3 note citing exact measured metrics."""
    hp = best_entry["hyperparams"]
    cw = hp.get("class_weight")
    cw_label = "balanced" if cw == "balanced" else "default"
    reg_label = f"alpha={hp['alpha']}" if "alpha" in hp else f"C={hp['C']}"
    return [
        f"We extracted TF-IDF unigram and bigram features (max 15,000, min_df=2, sublinear_tf=True) producing {vocab_size:,} terms from cleaned tweets.",
        "Text cleaning ran outside the serialized pipeline via src/preprocessing.py while preserving negations so phrases like 'not good' remain distinct.",
        "TF-IDF helps learning by downweighting ubiquitous words and amplifying discriminative cues such as 'delay', 'thanks', 'cancel', and negation bigrams.",
        f"We trained a lightweight Logistic Regression classifier ({reg_label}, class_weight={cw_label}) alongside LinearSVC and Decision Tree benchmarks.",
        f"Selected via an equal accuracy/macro-F1 validation criterion, the model trained in {best_entry['train_time_s']:.3f}s on {train_rows:,} tweets with calibrated probabilities.",
        f"On the {val_rows:,}-tweet validation split, it achieved {best_entry['val_accuracy'] * 100:.2f}% accuracy, {best_entry['val_macro_f1'] * 100:.2f}% macro-F1, and {best_entry['val_log_loss']:.4f} log-loss.",
        "Its compact linear design delivers low-latency CPU inference and strong interpretability while keeping the unseen test set untouched for Module 4.",
    ]


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    ensure_dirs()
    train_df = _load_split(TRAIN_PATH)
    val_df = _load_split(VAL_PATH)

    X_train = [clean_text(t) for t in train_df["text"].tolist()]
    y_train = train_df["label"].to_numpy()
    X_val = [clean_text(t) for t in val_df["text"].tolist()]
    y_val = val_df["label"].to_numpy()

    lr1_params, lr1_est = _make_logreg(1.0, None)
    lr1_bal_params, lr1_bal_est = _make_logreg(1.0, "balanced")
    lr2_params, lr2_est = _make_logreg(2.0, None)

    candidates = [
        ("logreg_c1_default", "LogisticRegression", lr1_params, lr1_est, True),
        ("logreg_c1_balanced", "LogisticRegression", lr1_bal_params, lr1_bal_est, True),
        ("logreg_c2_default", "LogisticRegression", lr2_params, lr2_est, True),
        (
            "linear_svc_ref",
            "LinearSVC",
            {"C": 1.0, "dual": "auto", "random_state": RANDOM_STATE},
            LinearSVC(C=1.0, dual="auto", random_state=RANDOM_STATE),
            False,
        ),
        (
            "decision_tree_ref",
            "DecisionTreeClassifier",
            {"max_depth": 30, "random_state": RANDOM_STATE},
            DecisionTreeClassifier(max_depth=30, random_state=RANDOM_STATE),
            False,
        ),
    ]

    comparison_results: List[Dict[str, Any]] = []
    lr_estimators: Dict[str, Any] = {}
    for name, family, params, est, deployable in candidates:
        pipe = _build_pipeline(est)
        res = _evaluate_model(pipe, X_train, y_train, X_val, y_val, name, family, params, deployable)
        comparison_results.append(res)
        if deployable:
            lr_estimators[name] = (params, est)
        print(
            f"[module3] {name:20s} | val_acc={res['val_accuracy']:.4f} | "
            f"macro_f1={res['val_macro_f1']:.4f} | log_loss={res['val_log_loss']} | "
            f"time={res['train_time_s']:.3f}s"
        )

    # Select best deployable LogisticRegression by equal accuracy & macro-F1 trade-off
    deployable_results = [r for r in comparison_results if r["deployable_candidate"]]
    best_entry = max(
        deployable_results,
        key=lambda r: (
            r["selection_score_acc_macro_f1_avg"],
            r["val_macro_f1"],
            -(r["val_log_loss"] if r["val_log_loss"] is not None else 999.0),
        ),
    )
    best_name = best_entry["name"]
    best_params = dict(lr_estimators[best_name][0])

    # Refit a clean final pipeline strictly on train.csv (val.csv & test.csv stay untouched)
    final_clf = LogisticRegression(**best_params)
    final_pipe = _build_pipeline(final_clf)
    t0 = time.perf_counter()
    final_pipe.fit(X_train, y_train)
    refit_time_s = round(time.perf_counter() - t0, 4)

    classes = [str(c) for c in final_pipe.named_steps["clf"].classes_]
    assert classes == LABEL_ORDER, f"Unexpected class order: {classes} != {LABEL_ORDER}"

    top_ngrams = _extract_top_ngrams(final_pipe, top_k=10)
    vocab_size = int(len(final_pipe.named_steps["tfidf"].vocabulary_))
    note_lines = _build_module3_note(best_entry, vocab_size, len(train_df), len(val_df))

    # Save pickle-safe pipeline
    joblib.dump(final_pipe, MODEL_PATH, compress=3)

    comparison_payload = {
        "module": "Module 3 — Feature Extraction & Model Building (Option A: ML)",
        "selection_criterion": (
            "Highest equal-weighted average of validation accuracy and validation macro-F1 "
            "among deployable LogisticRegression models (calibrated predict_proba required for "
            "dashboard confidence bars and spike alerting). Tie-breakers: higher macro-F1, lower log-loss."
        ),
        "selected_model": best_name,
        "selection_rationale": (
            f"Selected {best_name} because it achieved the highest composite score "
            f"({best_entry['selection_score_acc_macro_f1_avg']:.4f}: "
            f"val_accuracy={best_entry['val_accuracy']:.4f}, val_macro_f1={best_entry['val_macro_f1']:.4f}, "
            f"val_log_loss={best_entry['val_log_loss']:.4f}) among calibrated LogisticRegression configs."
        ),
        "tfidf_params": {
            **TFIDF_PARAMS,
            "ngram_range": list(TFIDF_PARAMS["ngram_range"]),
        },
        "train_rows": int(len(train_df)),
        "val_rows": int(len(val_df)),
        "test_set_used": False,
        "candidates": comparison_results,
        "module3_note_line_count": len(note_lines),
        "module3_note_lines": note_lines,
    }
    comp_path = OUTPUTS_DIR / "m3_model_comparison.json"
    comp_path.write_text(json.dumps(comparison_payload, indent=2, ensure_ascii=False), encoding="utf-8")

    metadata_payload = {
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "python_version": platform.python_version(),
        "sklearn_version": sklearn.__version__,
        "joblib_version": joblib.__version__,
        "model_path": MODEL_PATH.relative_to(PROJECT_ROOT).as_posix(),
        "model_size_bytes": int(MODEL_PATH.stat().st_size),
        "selected_model_name": best_name,
        "model_family": "TfidfVectorizer + LogisticRegression",
        "pickle_safe_no_custom_callables": True,
        "preprocessing_note": (
            "Call src.preprocessing.clean_text(text) explicitly before "
            "pipeline.predict()/predict_proba()."
        ),
        "tfidf_params": {
            **TFIDF_PARAMS,
            "ngram_range": list(TFIDF_PARAMS["ngram_range"]),
        },
        "classifier_params": best_params,
        "feature_count": vocab_size,
        "label_order": classes,
        "train_rows": int(len(train_df)),
        "val_rows": int(len(val_df)),
        "train_time_s": refit_time_s,
        "train_accuracy": best_entry["train_accuracy"],
        "val_accuracy": best_entry["val_accuracy"],
        "val_macro_precision": best_entry["val_macro_precision"],
        "val_macro_recall": best_entry["val_macro_recall"],
        "val_macro_f1": best_entry["val_macro_f1"],
        "val_weighted_f1": best_entry["val_weighted_f1"],
        "val_log_loss": best_entry["val_log_loss"],
        "val_per_class_f1": best_entry["val_per_class_f1"],
        "top_ngrams_per_class": top_ngrams,
        "compatibility_note": (
            "If running on another Python/scikit-learn version (e.g., Windows Python 3.10 "
            "with sklearn 1.5.1), re-run src/module3_train.py locally to match runtime versions."
        ),
    }
    MODEL_META_PATH.write_text(json.dumps(metadata_payload, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"[module3] Selected: {best_name} (refit in {refit_time_s:.3f}s, {vocab_size:,} TF-IDF features)")
    print(f"[module3] Wrote {MODEL_PATH.relative_to(PROJECT_ROOT).as_posix()} ({MODEL_PATH.stat().st_size:,} bytes)")
    print(f"[module3] Wrote {MODEL_META_PATH.relative_to(PROJECT_ROOT).as_posix()} ({MODEL_META_PATH.stat().st_size:,} bytes)")
    print(f"[module3] Wrote {comp_path.relative_to(PROJECT_ROOT).as_posix()} ({comp_path.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
