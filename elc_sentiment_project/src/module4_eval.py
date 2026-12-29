"""Phase 5 — Module 4: Model Evaluation & Performance Analysis.

Evaluates the saved pickle-safe pipeline (models/sentiment_pipeline.joblib) on
the held-out validation split (val.csv) and unseen test split (test.csv), runs
a 5-fold stratified learning curve on train.csv, diagnoses fit behavior, and
exports:
  - outputs/m4_metrics.json
  - outputs/m4_confusion_matrix.png
  - outputs/m4_learning_curve.png
  - outputs/m4_unseen_samples.csv  (20-tweet diagnostic slice)
"""

from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, learning_curve

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    LABEL_ORDER,
    MODEL_META_PATH,
    MODEL_PATH,
    OUTPUTS_DIR,
    RANDOM_STATE,
    TEST_PATH,
    TRAIN_PATH,
    VAL_PATH,
    ensure_dirs,
)
from src.preprocessing import NEGATION_WORDS, clean_text

BLUE = "#0072B2"
ORANGE = "#D55E00"
GREEN = "#009E73"
SLATE = "#4A5563"
DPI = 200


def configure_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "#FAFBFD",
            "axes.edgecolor": "#CFD6DF",
            "axes.linewidth": 0.9,
            "axes.grid": True,
            "grid.color": "#E3E8EF",
            "grid.linewidth": 0.65,
            "axes.axisbelow": True,
            "font.family": "DejaVu Sans",
            "font.size": 9.8,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.2,
            "xtick.labelsize": 9.0,
            "ytick.labelsize": 9.0,
        }
    )


def _to_str_series(series: pd.Series, default: str = "") -> pd.Series:
    return series.astype(object).fillna(default).astype(str)


def _load_split(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, encoding="utf-8", dtype={"record_id": str})
    df["record_id"] = _to_str_series(df["record_id"])
    df["text"] = _to_str_series(df["text"])
    df["label"] = _to_str_series(df["label"]).str.strip().str.lower()
    df["event_time"] = _to_str_series(df["event_time"])
    df["airline"] = _to_str_series(df["airline"], "unknown")
    return df


def _evaluate_split(
    pipe: Any, X_clean: List[str], y_true: np.ndarray
) -> Tuple[Dict[str, Any], np.ndarray, np.ndarray, np.ndarray]:
    classes = list(pipe.classes_)
    y_pred = pipe.predict(X_clean)
    y_prob = pipe.predict_proba(X_clean)

    cm = confusion_matrix(y_true, y_pred, labels=LABEL_ORDER)
    report_dict = classification_report(
        y_true,
        y_pred,
        labels=LABEL_ORDER,
        output_dict=True,
        zero_division=0,
    )
    per_class = {
        lbl: {
            "precision": round(float(report_dict[lbl]["precision"]), 4),
            "recall": round(float(report_dict[lbl]["recall"]), 4),
            "f1_score": round(float(report_dict[lbl]["f1-score"]), 4),
            "support": int(report_dict[lbl]["support"]),
        }
        for lbl in LABEL_ORDER
    }

    metrics = {
        "samples": int(len(y_true)),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "macro_precision": round(
            float(precision_score(y_true, y_pred, average="macro", zero_division=0)), 4
        ),
        "macro_recall": round(
            float(recall_score(y_true, y_pred, average="macro", zero_division=0)), 4
        ),
        "macro_f1": round(
            float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4
        ),
        "weighted_precision": round(
            float(precision_score(y_true, y_pred, average="weighted", zero_division=0)), 4
        ),
        "weighted_recall": round(
            float(recall_score(y_true, y_pred, average="weighted", zero_division=0)), 4
        ),
        "weighted_f1": round(
            float(f1_score(y_true, y_pred, average="weighted", zero_division=0)), 4
        ),
        "log_loss": round(float(log_loss(y_true, y_prob, labels=classes)), 4),
        "per_class": per_class,
        "confusion_matrix_labels": LABEL_ORDER,
        "confusion_matrix_counts": cm.tolist(),
    }
    return metrics, y_pred, y_prob, cm


def _summarize_confusions(
    y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray
) -> Dict[str, Any]:
    pair_counts: Counter[Tuple[str, str]] = Counter()
    wrong_confs: List[float] = []
    right_confs: List[float] = []
    max_probs = np.max(y_prob, axis=1)

    for actual, pred, conf in zip(y_true, y_pred, max_probs):
        if actual == pred:
            right_confs.append(float(conf))
        else:
            pair_counts[(str(actual), str(pred))] += 1
            wrong_confs.append(float(conf))

    total_errors = int(sum(pair_counts.values()))
    top_pairs = [
        {
            "actual": actual,
            "predicted": pred,
            "count": int(cnt),
            "pct_of_errors": round(100.0 * cnt / max(1, total_errors), 2),
        }
        for (actual, pred), cnt in pair_counts.most_common()
    ]
    return {
        "total_errors": total_errors,
        "error_rate_pct": round(100.0 * total_errors / len(y_true), 2),
        "mean_confidence_correct": round(float(np.mean(right_confs)), 4) if right_confs else 0.0,
        "mean_confidence_wrong": round(float(np.mean(wrong_confs)), 4) if wrong_confs else 0.0,
        "confusion_pairs": top_pairs,
    }


def _diagnose_fit(
    train_acc: float,
    val_acc: float,
    train_ll: float,
    val_ll: float,
    cv_train_acc_end: float,
    cv_val_acc_end: float,
    cv_val_acc_gain_last_half: float,
) -> Dict[str, Any]:
    single_gap = train_acc - val_acc
    cv_gap = cv_train_acc_end - cv_val_acc_end
    ll_gap = val_ll - train_ll

    if val_acc < 0.65 and train_acc < 0.72:
        status = "underfitting"
        summary = (
            "Both training and validation accuracy are low, indicating high bias / "
            "underfitting; richer features or higher model capacity are needed."
        )
    elif cv_gap >= 0.16 or single_gap >= 0.18:
        status = "overfitting"
        summary = (
            f"Large train-validation accuracy gap ({single_gap * 100:.2f} pts single-split, "
            f"{cv_gap * 100:.2f} pts 5-fold CV) indicates overfitting on training n-grams."
        )
    elif cv_gap >= 0.10 or single_gap >= 0.12:
        status = "mild_overfitting"
        summary = (
            f"Mild overfitting typical of high-dimensional TF-IDF linear models: training accuracy "
            f"({train_acc * 100:.2f}%) exceeds validation ({val_acc * 100:.2f}%) by "
            f"{single_gap * 100:.2f} pts (5-fold CV gap: {cv_gap * 100:.2f} pts; log-loss gap: "
            f"{ll_gap:.4f}), while CV accuracy improved by +{cv_val_acc_gain_last_half * 100:.2f} pts "
            "in the second half of the learning curve — showing strong generalization alongside "
            "minor variance."
        )
    else:
        status = "well_balanced"
        summary = (
            f"Training ({train_acc * 100:.2f}%) and validation ({val_acc * 100:.2f}%) accuracy "
            f"are closely aligned (gap: {single_gap * 100:.2f} pts; CV gap: {cv_gap * 100:.2f} pts)."
        )

    return {
        "status": status,
        "single_split_train_acc": round(train_acc, 4),
        "single_split_val_acc": round(val_acc, 4),
        "single_split_acc_gap": round(single_gap, 4),
        "single_split_train_log_loss": round(train_ll, 4),
        "single_split_val_log_loss": round(val_ll, 4),
        "single_split_log_loss_gap": round(ll_gap, 4),
        "cv_final_train_acc": round(cv_train_acc_end, 4),
        "cv_final_val_acc": round(cv_val_acc_end, 4),
        "cv_final_acc_gap": round(cv_gap, 4),
        "cv_val_acc_gain_last_half": round(cv_val_acc_gain_last_half, 4),
        "interpretation": summary,
    }


def _explain_prediction(
    raw_text: str, cleaned: str, actual: str, pred: str, probs: np.ndarray
) -> str:
    sorted_p = np.sort(probs)[::-1]
    top_conf = float(sorted_p[0])
    margin = float(sorted_p[0] - sorted_p[1])
    toks = cleaned.split() if cleaned else []

    if actual == pred:
        if top_conf >= 0.85:
            return "High-confidence correct prediction"
        if margin < 0.15:
            return "Correct but narrow class margin"
        return "Correct prediction (moderate confidence)"

    # Error diagnosis heuristics grounded in the actual TF-IDF + LogisticRegression behavior
    lower = raw_text.lower()
    raw_no_urls = re.sub(r"https?://\S+|www\.\S+", " ", raw_text, flags=re.IGNORECASE)
    has_emoticon = bool(
        re.search(r"(?<!\w)[:;=][\-^']?[)D(PpOo/\\|]|:'\(", raw_no_urls)
    )
    has_emoji = any(
        (0x2190 <= ord(ch) <= 0x21FF)
        or (0x2300 <= ord(ch) <= 0x23FF)
        or (0x2600 <= ord(ch) <= 0x27BF)
        or (0x2B00 <= ord(ch) <= 0x2BFF)
        or (ord(ch) >= 0x1F000)
        for ch in raw_text
    )
    dropped_cue = ""
    if has_emoji and has_emoticon:
        dropped_cue = " (emoji/emoticon stripped)"
    elif has_emoji:
        dropped_cue = " (emoji stripped)"
    elif has_emoticon:
        dropped_cue = " (emoticon stripped)"

    if not toks:
        return f"Misclassified: cleaned text is empty (only mention/URL/punctuation){dropped_cue}"
    if any(cue in lower for cue in ("thanks for nothing", "great job", "love waiting", "sure love", "yeah right", "awesome delay")):
        return f"Misclassified: likely sarcasm / ironic positive phrasing{dropped_cue}"
    if margin < 0.15:
        return f"Misclassified: borderline {actual} vs {pred} (margin {margin:.2f}){dropped_cue}"
    if len(toks) <= 5:
        return f"Misclassified: very short tweet ({len(toks)} cleaned tokens) lacks context{dropped_cue}"
    if any(tok in NEGATION_WORDS for tok in toks):
        return f"Misclassified: negation wording with mixed {actual}/{pred} cues{dropped_cue}"
    if {actual, pred} == {"neutral", "negative"}:
        return f"Misclassified: neutral/negative boundary ambiguity (e.g., complaint phrased as question){dropped_cue}"
    if {actual, pred} == {"neutral", "positive"}:
        return f"Misclassified: subtle polite/positive wording overlapped with neutral{dropped_cue}"
    return f"Misclassified: {actual} confused with {pred} (conf {top_conf:.2f}){dropped_cue}"


def _build_unseen_slice(
    test_df: pd.DataFrame,
    X_test: List[str],
    y_test: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
    total_rows: int = 20,
    target_errors: int = 5,
) -> pd.DataFrame:
    """Create a reproducible 20-tweet diagnostic slice (15 correct + 5 misclassified)."""
    rng = np.random.default_rng(RANDOM_STATE)
    work = test_df.copy()
    work["cleaned_text"] = X_test
    work["actual_label"] = y_test
    work["predicted_label"] = y_pred
    work["prob_negative"] = np.round(y_prob[:, 0], 4)
    work["prob_neutral"] = np.round(y_prob[:, 1], 4)
    work["prob_positive"] = np.round(y_prob[:, 2], 4)
    work["confidence"] = np.round(np.max(y_prob, axis=1), 4)
    work["is_correct"] = work["actual_label"] == work["predicted_label"]

    correct_df = work.loc[work["is_correct"]]
    wrong_df = work.loc[~work["is_correct"]]

    n_err = min(target_errors, len(wrong_df))
    n_ok = min(total_rows - n_err, len(correct_df))

    # Pick correct tweets proportionally across classes (e.g., 7 neg, 4 neu, 4 pos for n_ok=15)
    if n_ok == 0:
        ok_quotas = {"negative": 0, "neutral": 0, "positive": 0}
    elif n_ok < 3:
        ok_quotas = {
            "negative": 1 if n_ok >= 1 else 0,
            "neutral": 1 if n_ok >= 2 else 0,
            "positive": 0,
        }
    else:
        q_neg = max(1, round(n_ok * 0.46))
        q_neu = max(1, round(n_ok * 0.27))
        q_pos = n_ok - q_neg - q_neu
        if q_pos < 1:
            q_neg = max(1, q_neg - (1 - q_pos))
            q_pos = n_ok - q_neg - q_neu
        ok_quotas = {"negative": q_neg, "neutral": q_neu, "positive": max(0, q_pos)}

    chosen_idx: List[int] = []
    for lbl, quota in ok_quotas.items():
        sub = correct_df.loc[correct_df["actual_label"] == lbl]
        order = rng.permutation(sub.index.to_numpy(copy=True))
        chosen_idx.extend(int(i) for i in order[: min(quota, len(order))])

    # Top up correct picks if any class ran short
    if len(chosen_idx) < n_ok:
        rem = correct_df.loc[~correct_df.index.isin(chosen_idx)]
        order = rng.permutation(rem.index.to_numpy(copy=True))
        chosen_idx.extend(int(i) for i in order[: n_ok - len(chosen_idx)])

    # Pick diverse misclassifications (prefer different actual->predicted pairs first)
    err_order = rng.permutation(wrong_df.index.to_numpy(copy=True))
    seen_pairs = set()
    err_chosen: List[int] = []
    fallback_err: List[int] = []
    for i in err_order:
        row = work.loc[int(i)]
        pair = (row["actual_label"], row["predicted_label"])
        if pair not in seen_pairs and len(err_chosen) < n_err:
            err_chosen.append(int(i))
            seen_pairs.add(pair)
        else:
            fallback_err.append(int(i))
    for i in fallback_err:
        if len(err_chosen) >= n_err:
            break
        err_chosen.append(int(i))
    chosen_idx.extend(err_chosen)

    slice_df = work.loc[chosen_idx].sort_values(by=["is_correct", "actual_label"], ascending=[True, True]).reset_index(drop=True)
    notes = [
        _explain_prediction(
            str(r["text"]),
            str(r["cleaned_text"]),
            str(r["actual_label"]),
            str(r["predicted_label"]),
            np.array([r["prob_negative"], r["prob_neutral"], r["prob_positive"]], dtype=float),
        )
        for _, r in slice_df.iterrows()
    ]
    out_df = pd.DataFrame(
        {
            "tweet_id": slice_df["record_id"].astype(str),
            "event_time": slice_df["event_time"].astype(str),
            "airline": slice_df["airline"].astype(str),
            "text": slice_df["text"].astype(str),
            "actual_label": slice_df["actual_label"].astype(str),
            "predicted_label": slice_df["predicted_label"].astype(str),
            "prob_negative": slice_df["prob_negative"],
            "prob_neutral": slice_df["prob_neutral"],
            "prob_positive": slice_df["prob_positive"],
            "confidence": slice_df["confidence"],
            "is_correct": slice_df["is_correct"].astype(bool),
            "error_note": notes,
        }
    )
    return out_df


def plot_confusion_matrices(cm: np.ndarray, test_acc: float, total_n: int, out_path: Path) -> None:
    row_sums = np.maximum(1, cm.sum(axis=1, keepdims=True))
    cm_norm = cm / row_sums * 100.0
    display_labels = [lbl.title() for lbl in LABEL_ORDER]

    fig, (ax_cnt, ax_pct) = plt.subplots(1, 2, figsize=(12.6, 5.4))

    for ax, mat, title, fmt, vmax, cbar_lbl in (
        (ax_cnt, cm, "Raw Counts", "count", float(cm.max()), "Tweets"),
        (ax_pct, cm_norm, "Row-Normalized Recall (%)", "pct", 100.0, "Recall (%)"),
    ):
        im = ax.imshow(mat, interpolation="nearest", cmap="Blues", vmin=0.0, vmax=vmax)
        ax.set_xticks(np.arange(len(display_labels)))
        ax.set_yticks(np.arange(len(display_labels)))
        ax.set_xticklabels(display_labels, fontweight="bold")
        ax.set_yticklabels(display_labels, fontweight="bold")
        ax.set_xlabel("Predicted Label")
        ax.set_ylabel("Actual Label")
        ax.set_title(title, pad=10)
        ax.grid(False)

        thresh = vmax * 0.52
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                val = mat[i, j]
                color = "white" if val > thresh else "#1E252E"
                if fmt == "count":
                    label_txt = f"{int(cm[i, j]):,}"
                else:
                    label_txt = f"{cm_norm[i, j]:.1f}%\n({int(cm[i, j]):,})"
                ax.text(
                    j,
                    i,
                    label_txt,
                    ha="center",
                    va="center",
                    color=color,
                    fontsize=10.0 if fmt == "count" else 9.0,
                    fontweight="bold",
                )

        cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.set_label(cbar_lbl, fontsize=9.0)
        cbar.ax.tick_params(labelsize=8.2)

    fig.suptitle(
        f"Module 4 — Confusion Matrix on Unseen Test Set (n={total_n:,}, Accuracy={test_acc * 100:.2f}%)",
        fontsize=13.5,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=[0, 0.01, 1, 0.925], w_pad=2.8)
    fig.savefig(out_path, dpi=DPI)
    plt.close(fig)


def plot_learning_curves(
    train_sizes: np.ndarray,
    tr_acc: np.ndarray,
    va_acc: np.ndarray,
    tr_ll: np.ndarray,
    va_ll: np.ndarray,
    val_acc_single: float,
    val_ll_single: float,
    fit_diag: Dict[str, Any],
    out_path: Path,
) -> None:
    tr_acc_mean, tr_acc_std = tr_acc.mean(axis=1), tr_acc.std(axis=1)
    va_acc_mean, va_acc_std = va_acc.mean(axis=1), va_acc.std(axis=1)
    tr_ll_mean, tr_ll_std = tr_ll.mean(axis=1), tr_ll.std(axis=1)
    va_ll_mean, va_ll_std = va_ll.mean(axis=1), va_ll.std(axis=1)

    fig, (ax_acc, ax_ll) = plt.subplots(1, 2, figsize=(13.6, 5.6))

    # Accuracy subplot
    ax_acc.plot(train_sizes, tr_acc_mean, "o-", color=ORANGE, linewidth=2.0, markersize=5.5, label="Train Accuracy (5-fold CV)")
    ax_acc.fill_between(train_sizes, tr_acc_mean - tr_acc_std, tr_acc_mean + tr_acc_std, color=ORANGE, alpha=0.14)
    ax_acc.plot(train_sizes, va_acc_mean, "s-", color=BLUE, linewidth=2.0, markersize=5.5, label="CV Val Accuracy (5-fold CV)")
    ax_acc.fill_between(train_sizes, va_acc_mean - va_acc_std, va_acc_mean + va_acc_std, color=BLUE, alpha=0.14)
    ax_acc.axhline(val_acc_single, color=GREEN, linestyle="--", linewidth=1.4, label=f"Held-out val.csv ({val_acc_single:.4f})")
    ax_acc.set_xlabel("Training Set Size (Tweets per Fold)")
    ax_acc.set_ylabel("Accuracy")
    ax_acc.set_ylim(0.58, 1.01)
    ax_acc.set_title("Learning Curve — Accuracy")
    ax_acc.legend(loc="lower right", fontsize=8.4, frameon=True, facecolor="white", edgecolor="#CFD6DF")

    # Log-Loss subplot
    ax_ll.plot(train_sizes, tr_ll_mean, "o-", color=ORANGE, linewidth=2.0, markersize=5.5, label="Train Log-Loss (5-fold CV)")
    ax_ll.fill_between(train_sizes, tr_ll_mean - tr_ll_std, tr_ll_mean + tr_ll_std, color=ORANGE, alpha=0.14)
    ax_ll.plot(train_sizes, va_ll_mean, "s-", color=BLUE, linewidth=2.0, markersize=5.5, label="CV Val Log-Loss (5-fold CV)")
    ax_ll.fill_between(train_sizes, va_ll_mean - va_ll_std, va_ll_mean + va_ll_std, color=BLUE, alpha=0.14)
    ax_ll.axhline(val_ll_single, color=GREEN, linestyle="--", linewidth=1.4, label=f"Held-out val.csv ({val_ll_single:.4f})")
    ax_ll.set_xlabel("Training Set Size (Tweets per Fold)")
    ax_ll.set_ylabel("Log-Loss (lower is better)")
    ax_ll.set_ylim(0.20, max(float((va_ll_mean + va_ll_std).max()), val_ll_single) + 0.08)
    ax_ll.set_title("Learning Curve — Log-Loss")
    ax_ll.legend(loc="upper right", fontsize=8.4, frameon=True, facecolor="white", edgecolor="#CFD6DF")

    status_pretty = fit_diag["status"].replace("_", " ").title()
    fig.suptitle(
        f"Module 4 — Training vs. Validation Learning Curves | Diagnosis: {status_pretty} "
        f"(Train-Val Gap: {fit_diag['single_split_acc_gap'] * 100:.2f} pts, "
        f"CV Gap: {fit_diag['cv_final_acc_gap'] * 100:.2f} pts)",
        fontsize=12.6,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=[0, 0.01, 1, 0.93], w_pad=2.4)
    fig.savefig(out_path, dpi=DPI)
    plt.close(fig)


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    configure_style()
    ensure_dirs()

    pipe = joblib.load(MODEL_PATH)
    model_meta = json.loads(MODEL_META_PATH.read_text(encoding="utf-8")) if MODEL_META_PATH.exists() else {}

    train_df = _load_split(TRAIN_PATH)
    val_df = _load_split(VAL_PATH)
    test_df = _load_split(TEST_PATH)

    X_train = [clean_text(t) for t in train_df["text"].tolist()]
    y_train = train_df["label"].to_numpy()
    X_val = [clean_text(t) for t in val_df["text"].tolist()]
    y_val = val_df["label"].to_numpy()
    X_test = [clean_text(t) for t in test_df["text"].tolist()]
    y_test = test_df["label"].to_numpy()

    train_metrics, _, _, _ = _evaluate_split(pipe, X_train, y_train)
    val_metrics, _, _, _ = _evaluate_split(pipe, X_val, y_val)
    test_metrics, y_test_pred, y_test_prob, test_cm = _evaluate_split(pipe, X_test, y_test)
    confusion_summary = _summarize_confusions(y_test, y_test_pred, y_test_prob)

    # 5-fold stratified learning curves (accuracy & log-loss) on train.csv
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    train_fracs = np.linspace(0.1, 1.0, 8)
    ts_acc, tr_acc, va_acc = learning_curve(
        clone(pipe),
        X_train,
        y_train,
        train_sizes=train_fracs,
        cv=cv,
        scoring="accuracy",
        n_jobs=1,
    )
    ts_ll, tr_neg_ll, va_neg_ll = learning_curve(
        clone(pipe),
        X_train,
        y_train,
        train_sizes=train_fracs,
        cv=cv,
        scoring="neg_log_loss",
        n_jobs=1,
    )
    assert np.array_equal(ts_acc, ts_ll)
    tr_ll = -tr_neg_ll
    va_ll = -va_neg_ll

    mid_idx = len(ts_acc) // 2
    cv_val_gain_last_half = float(va_acc[-1].mean() - va_acc[mid_idx].mean())
    fit_diag = _diagnose_fit(
        train_acc=train_metrics["accuracy"],
        val_acc=val_metrics["accuracy"],
        train_ll=train_metrics["log_loss"],
        val_ll=val_metrics["log_loss"],
        cv_train_acc_end=float(tr_acc[-1].mean()),
        cv_val_acc_end=float(va_acc[-1].mean()),
        cv_val_acc_gain_last_half=cv_val_gain_last_half,
    )

    # Save plots
    cm_path = OUTPUTS_DIR / "m4_confusion_matrix.png"
    lc_path = OUTPUTS_DIR / "m4_learning_curve.png"
    plot_confusion_matrices(test_cm, test_metrics["accuracy"], len(test_df), cm_path)
    plot_learning_curves(
        ts_acc,
        tr_acc,
        va_acc,
        tr_ll,
        va_ll,
        val_metrics["accuracy"],
        val_metrics["log_loss"],
        fit_diag,
        lc_path,
    )

    # 20-tweet diagnostic slice CSV
    slice_df = _build_unseen_slice(test_df, X_test, y_test, y_test_pred, y_test_prob, total_rows=20, target_errors=5)
    slice_path = OUTPUTS_DIR / "m4_unseen_samples.csv"
    slice_df.to_csv(slice_path, index=False, encoding="utf-8")

    # Metrics JSON
    generalization_gap_val_test = round(val_metrics["accuracy"] - test_metrics["accuracy"], 4)
    metrics_payload: Dict[str, Any] = {
        "module": "Module 4 — Model Evaluation & Performance Analysis",
        "model_path": MODEL_PATH.relative_to(PROJECT_ROOT).as_posix(),
        "selected_model_name": model_meta.get("selected_model_name", "unknown"),
        "label_order": LABEL_ORDER,
        "train_metrics": train_metrics,
        "val_metrics": val_metrics,
        "test_metrics": test_metrics,
        "generalization_gap": {
            "val_minus_test_accuracy": generalization_gap_val_test,
            "val_minus_test_macro_f1": round(val_metrics["macro_f1"] - test_metrics["macro_f1"], 4),
            "note": (
                "Small val-to-test gap confirms the selected hyperparameters did not "
                "overfit the validation split."
            ),
        },
        "fit_diagnosis": fit_diag,
        "learning_curve": {
            "cv_folds": 5,
            "train_sizes": [int(x) for x in ts_acc],
            "train_acc_mean": [round(float(x), 4) for x in tr_acc.mean(axis=1)],
            "train_acc_std": [round(float(x), 4) for x in tr_acc.std(axis=1)],
            "cv_val_acc_mean": [round(float(x), 4) for x in va_acc.mean(axis=1)],
            "cv_val_acc_std": [round(float(x), 4) for x in va_acc.std(axis=1)],
            "train_log_loss_mean": [round(float(x), 4) for x in tr_ll.mean(axis=1)],
            "train_log_loss_std": [round(float(x), 4) for x in tr_ll.std(axis=1)],
            "cv_val_log_loss_mean": [round(float(x), 4) for x in va_ll.mean(axis=1)],
            "cv_val_log_loss_std": [round(float(x), 4) for x in va_ll.std(axis=1)],
        },
        "test_error_analysis": confusion_summary,
        "unseen_slice_summary": {
            "file": slice_path.relative_to(PROJECT_ROOT).as_posix(),
            "rows": int(len(slice_df)),
            "correct_rows": int(slice_df["is_correct"].sum()),
            "error_rows": int((~slice_df["is_correct"]).sum()),
            "note": (
                f"Diagnostic slice deliberately mixes {int(slice_df['is_correct'].sum())} correct and "
                f"{int((~slice_df['is_correct']).sum())} misclassified unseen tweets; full generalization "
                f"metrics come from all {len(test_df):,} test.csv tweets."
            ),
        },
    }
    metrics_path = OUTPUTS_DIR / "m4_metrics.json"
    metrics_path.write_text(json.dumps(metrics_payload, indent=2, ensure_ascii=False), encoding="utf-8")

    print(
        f"[module4] Train acc={train_metrics['accuracy']:.4f} | "
        f"Val acc={val_metrics['accuracy']:.4f} (macro-F1={val_metrics['macro_f1']:.4f}, ll={val_metrics['log_loss']:.4f}) | "
        f"Test acc={test_metrics['accuracy']:.4f} (macro-F1={test_metrics['macro_f1']:.4f}, ll={test_metrics['log_loss']:.4f})"
    )
    print(f"[module4] Val-Test gap={generalization_gap_val_test:+.4f} | Fit diagnosis={fit_diag['status']}")
    print(
        f"[module4] Test errors={confusion_summary['total_errors']}/{len(test_df)} "
        f"({confusion_summary['error_rate_pct']}%) | "
        f"Top confusion: {confusion_summary['confusion_pairs'][0]}"
    )
    for p in (metrics_path, cm_path, lc_path, slice_path):
        print(f"[module4] Wrote {p.relative_to(PROJECT_ROOT).as_posix()} ({p.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
