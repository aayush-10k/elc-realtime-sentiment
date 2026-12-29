"""Phase 7 — Module 6: AI Exploration Experiments.

Runs 3 reproducible exploration experiments using the exact deployed pipeline
(models/sentiment_pipeline.joblib) and shared cleaner (src.preprocessing.clean_text):
  1. Unexpected / Out-of-Distribution inputs -> outputs/m6_exp1_unexpected.csv
  2. Real-world everyday student inputs        -> outputs/m6_exp2_realworld.csv
  3. Controlled single-condition perturbations -> outputs/m6_exp3_perturbations.csv
                                                  outputs/m6_perturbation_shifts.png
  Summary JSON                                 -> outputs/m6_summary.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import LABEL_ORDER, MODEL_PATH, OUTPUTS_DIR, ensure_dirs
from src.preprocessing import clean_text

BLUE = "#0072B2"
ORANGE = "#D55E00"
GREEN = "#009E73"
SLATE = "#5F6B7A"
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
            "font.size": 9.6,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.0,
            "xtick.labelsize": 8.8,
            "ytick.labelsize": 8.8,
        }
    )


def _predict_row(pipe: Any, text: str) -> Tuple[str, str, np.ndarray, float]:
    cleaned = clean_text(text)
    probs = pipe.predict_proba([cleaned])[0]
    classes = [str(c) for c in pipe.classes_]
    idx = int(np.argmax(probs))
    return cleaned, classes[idx], probs, float(probs[idx])


def _vocab_coverage(cleaned: str, vocab: Set[str]) -> Tuple[List[str], List[str]]:
    toks = cleaned.split() if cleaned else []
    in_vocab = [t for t in toks if t in vocab]
    oov = [t for t in toks if t not in vocab]
    return in_vocab, oov


def _build_exp1_why(
    category: str,
    cleaned: str,
    expected: str,
    pred: str,
    conf: float,
    vocab: Set[str],
) -> str:
    in_v, oov = _vocab_coverage(cleaned, vocab)
    toks = cleaned.split() if cleaned else []
    bgs = [f"{a} {b}" for a, b in zip(toks, toks[1:]) if f"{a} {b}" in vocab]
    bg_note = f"; bigrams: {', '.join(bgs[:3])}" if bgs else ""
    if not cleaned:
        return (
            f"All characters stripped by clean_text(), leaving an empty vector; model falls back "
            f"to its fitted intercept baseline ({pred}, conf {conf:.2f}; neutral-leaning despite "
            f"majority-negative overall training priors)."
        )
    if category == "Sarcasm":
        if pred == expected:
            return (
                f"Matched via negative lexical cues rather than irony detection: bag-of-words "
                f"sums independent n-gram weights (in-vocab: {', '.join(in_v[:5]) or 'none'}{bg_note}) "
                f"where complaint cues outweigh sarcastic praise."
            )
        return (
            f"Missed sarcasm: bag-of-words adds independent n-gram weights "
            f"(in-vocab: {', '.join(in_v[:5]) or 'none'}{bg_note}) without pragmatic irony modeling."
        )
    if category == "Double Negation":
        verdict = "Matched" if pred == expected else "Missed"
        return (
            f"{verdict}: preserved negations remain linear features; TF-IDF cannot compose "
            f"long-range negation scope across clauses (in-vocab: {', '.join(in_v[:6]) or 'none'}{bg_note})."
        )
    if category == "Mixed Sentiment":
        return (
            f"Predicted {pred} ({conf:.2f}) by summing competing positive and negative n-grams "
            f"with no aspect-level separation (in-vocab: {', '.join(in_v[:6]) or 'none'}{bg_note})."
        )
    if category == "Gibberish":
        return (
            f"{len(oov)}/{len(in_v) + len(oov)} tokens are OOV, so prediction falls back to the "
            f"model's fitted intercept baseline ({pred}, conf {conf:.2f})."
        )
    # Unrelated Domain
    return (
        f"Out-of-domain text maps {len(in_v)}/{len(in_v) + len(oov)} tokens into airline TF-IDF "
        f"vocabulary ({', '.join(in_v[:5]) or 'none'}{bg_note}), yielding {pred} ({conf:.2f})."
    )


def run_exp1_unexpected(pipe: Any, vocab: Set[str]) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    cases = [
        ("Sarcasm", "Oh fantastic, another 6-hour delay with zero updates. Best day ever!", "negative"),
        ("Sarcasm", "Thanks for nothing, I sure love sleeping on the airport floor.", "negative"),
        ("Sarcasm", "Brilliant job losing my suitcase twice in one weekend, truly impressive!", "negative"),
        ("Double Negation", "I wouldn't say the flight was bad at all.", "positive"),
        ("Double Negation", "Not a single thing went wrong today, couldn't be happier!", "positive"),
        ("Mixed Sentiment", "Amazing cabin crew, awful delayed baggage service.", "neutral"),
        ("Mixed Sentiment", "Great seat comfort, though the check-in line took forever.", "neutral"),
        ("Unrelated Domain", "India chased down 280 runs in the final over to win the match.", "neutral"),
        ("Unrelated Domain", "Simmer garlic, tomatoes, and basil for 20 minutes to make pasta sauce.", "neutral"),
        ("Unrelated Domain", "Solve the quadratic equation x^2 - 5x + 6 = 0 for real roots.", "neutral"),
        ("Unrelated Domain", "ERROR 503: upstream database connection timed out after 3000ms.", "negative"),
        ("Emoji-Only", "😡😡😡👎", "negative"),
        ("Emoji-Only", "🎉😍🔥❤️", "positive"),
        ("Gibberish", "asdfghjkl qwert zxcvb mnbvc", "neutral"),
        ("Punctuation-Only", "!!! ??? ... ---", "neutral"),
    ]

    rows: List[Dict[str, Any]] = []
    for cat, text, expected in cases:
        cleaned, pred, probs, conf = _predict_row(pipe, text)
        matches = pred == expected
        why = _build_exp1_why(cat, cleaned, expected, pred, conf, vocab)
        rows.append(
            {
                "category": cat,
                "input_text": text,
                "expected_intuition": expected,
                "cleaned_text": cleaned,
                "predicted_label": pred,
                "confidence": round(conf, 4),
                "prob_negative": round(float(probs[0]), 4),
                "prob_neutral": round(float(probs[1]), 4),
                "prob_positive": round(float(probs[2]), 4),
                "matches_intuition": matches,
                "why_analysis": why,
            }
        )

    df = pd.DataFrame(rows)
    out_csv = OUTPUTS_DIR / "m6_exp1_unexpected.csv"
    df.to_csv(out_csv, index=False, encoding="utf-8")

    by_cat = {}
    for cat, grp in df.groupby("category", sort=True):
        by_cat[str(cat)] = {
            "total": int(len(grp)),
            "matched": int(grp["matches_intuition"].sum()),
            "agreement_rate_pct": round(100.0 * float(grp["matches_intuition"].mean()), 2),
        }

    summary = {
        "file": out_csv.relative_to(PROJECT_ROOT).as_posix(),
        "total_cases": int(len(df)),
        "matched_intuition": int(df["matches_intuition"].sum()),
        "agreement_rate_pct": round(100.0 * float(df["matches_intuition"].mean()), 2),
        "empty_cleaned_cases": int((df["cleaned_text"] == "").sum()),
        "by_category": by_cat,
    }
    return df, summary


def _build_exp2_why(
    domain: str,
    cleaned: str,
    true_label: str,
    pred: str,
    conf: float,
    vocab: Set[str],
    coefs: np.ndarray,
    feat_to_idx: Dict[str, int],
    classes: List[str],
) -> str:
    in_v, oov = _vocab_coverage(cleaned, vocab)
    toks = cleaned.split() if cleaned else []
    bgs = [f"{a} {b}" for a, b in zip(toks, toks[1:]) if f"{a} {b}" in vocab]
    pred_idx = classes.index(pred)
    scored = sorted(
        [(t, float(coefs[pred_idx, feat_to_idx[t]])) for t in set(in_v)],
        key=lambda x: x[1],
        reverse=True,
    )
    top_str = ", ".join(f"{t} ({w:+.2f})" for t, w in scored[:3]) if scored else "none"
    bg_str = ""
    if bgs:
        bg_scored = [(bg, float(coefs[pred_idx, feat_to_idx[bg]])) for bg in dict.fromkeys(bgs)]
        bg_str = "; bigrams: " + ", ".join(f"{bg} ({w:+.2f})" for bg, w in bg_scored[:2])
    outcome = "Correct" if true_label == pred else f"Error (true={true_label})"
    oov_lbl = "unigram" if len(oov) == 1 else "unigrams"
    oov_note = f"; {len(oov)} OOV {oov_lbl} ({', '.join(oov[:3])})" if oov else ""
    return (
        f"{outcome} in {domain}: predicted {pred} ({conf:.2f}); "
        f"top {pred} unigram weights: {top_str}{bg_str}{oov_note}."
    )


def run_exp2_realworld(
    pipe: Any, vocab: Set[str], test_accuracy: float, test_macro_f1: float
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    cases = [
        # 5 negative
        ("College", "The lab computers kept crashing right before our deadline submission.", "negative"),
        ("Food", "The canteen pasta was cold, overly salty, and completely tasteless.", "negative"),
        ("Apps", "This banking app freezes every time I try to complete a transfer.", "negative"),
        ("Weather", "Heavy traffic and flooding ruined my entire evening commute.", "negative"),
        ("Travel", "The metro broke down mid-route and left everyone waiting for 40 minutes.", "negative"),
        # 5 neutral
        ("College", "Our data structures exam is scheduled for Friday at 9 AM in Hall B.", "neutral"),
        ("Food", "The cafe opens at 8 AM and serves sandwiches, coffee, and tea.", "neutral"),
        ("Apps", "Version 2.4 of the calendar app adds a dark theme option in settings.", "neutral"),
        ("Weather", "The forecast expects partly cloudy skies and 24 degrees tomorrow.", "neutral"),
        ("Travel", "Platform 3 handles trains heading toward the central station.", "neutral"),
        # 5 positive
        ("College", "Our professor explained dynamic programming clearly with awesome examples!", "positive"),
        ("Food", "Freshly baked sourdough pizza and great service at the new corner spot!", "positive"),
        ("Apps", "Love how fast and clean the updated note-taking app feels now.", "positive"),
        ("Weather", "Cool breeze and sunny weather made our morning walk super pleasant.", "positive"),
        ("Travel", "The express bus arrived early and the whole trip was smooth and comfortable.", "positive"),
    ]

    vectorizer = pipe.named_steps["tfidf"]
    clf = pipe.named_steps["clf"]
    feat_to_idx = {str(k): int(v) for k, v in vectorizer.vocabulary_.items()}
    classes = [str(c) for c in clf.classes_]
    coefs = clf.coef_

    rows: List[Dict[str, Any]] = []
    for domain, text, true_label in cases:
        cleaned, pred, probs, conf = _predict_row(pipe, text)
        is_ok = pred == true_label
        why = _build_exp2_why(domain, cleaned, true_label, pred, conf, vocab, coefs, feat_to_idx, classes)
        rows.append(
            {
                "domain": domain,
                "input_text": text,
                "true_label": true_label,
                "cleaned_text": cleaned,
                "predicted_label": pred,
                "confidence": round(conf, 4),
                "prob_negative": round(float(probs[0]), 4),
                "prob_neutral": round(float(probs[1]), 4),
                "prob_positive": round(float(probs[2]), 4),
                "is_correct": is_ok,
                "why_analysis": why,
            }
        )

    df = pd.DataFrame(rows)
    out_csv = OUTPUTS_DIR / "m6_exp2_realworld.csv"
    df.to_csv(out_csv, index=False, encoding="utf-8")

    rw_acc = float(accuracy_score(df["true_label"], df["predicted_label"]))
    rw_macro_f1 = float(f1_score(df["true_label"], df["predicted_label"], labels=LABEL_ORDER, average="macro", zero_division=0))
    acc_delta = rw_acc - test_accuracy
    f1_delta = rw_macro_f1 - test_macro_f1

    by_domain = {
        str(dom): {
            "total": int(len(grp)),
            "correct": int(grp["is_correct"].sum()),
            "accuracy_pct": round(100.0 * float(grp["is_correct"].mean()), 2),
        }
        for dom, grp in df.groupby("domain", sort=True)
    }

    inv_vocab = {idx: tok for tok, idx in feat_to_idx.items()}
    neg_idx = classes.index("negative")
    top_neg_terms = [inv_vocab[int(i)] for i in np.argsort(coefs[neg_idx])[::-1][:5]]
    top_neg_str = ", ".join(f"'{t}'" for t in top_neg_terms)

    summary = {
        "file": out_csv.relative_to(PROJECT_ROOT).as_posix(),
        "total_sentences": int(len(df)),
        "correct": int(df["is_correct"].sum()),
        "realworld_accuracy": round(rw_acc, 4),
        "realworld_macro_f1": round(rw_macro_f1, 4),
        "heldout_test_accuracy": round(test_accuracy, 4),
        "heldout_test_macro_f1": round(test_macro_f1, 4),
        "accuracy_delta_vs_test": round(acc_delta, 4),
        "macro_f1_delta_vs_test": round(f1_delta, 4),
        "by_domain": by_domain,
        "domain_shift_note": (
            f"Real-world student sentences span 5 non-aviation domains (college, food, apps, "
            f"weather, travel), yielding {rw_acc * 100:.2f}% accuracy vs {test_accuracy * 100:.2f}% "
            f"on held-out airline tweets (delta {acc_delta * 100:+.2f} pts). Small sample size "
            f"(n={len(df)}) means each sentence shifts accuracy by {100.0 / len(df):.1f} pts; "
            f"top negative airline TF-IDF weights ({top_neg_str}) and domain-specific associations "
            "(e.g., 'clean' and 'feel' skewing negative) drive cross-domain errors."
        ),
    }
    return df, summary


def _explain_perturbation(
    condition: str,
    base_cleaned: str,
    pert_cleaned: str,
    base_pred: str,
    pert_pred: str,
    max_abs_shift: float,
    vocab: Set[str],
) -> str:
    if max_abs_shift < 1e-9 and base_cleaned == pert_cleaned:
        if condition == "emojis":
            return "Exact 0.0000 shift: clean_text() strips non-ASCII emojis before TF-IDF, so emoji sentiment is completely invisible."
        if condition == "all_caps":
            return "Exact 0.0000 shift: lowercasing in clean_text() maps ALL CAPS identically to mixed case."
        return "Exact 0.0000 shift: cleaned tokens were unchanged."

    base_set = set(base_cleaned.split())
    pert_set = set(pert_cleaned.split())
    added = sorted(pert_set - base_set)
    removed = sorted(base_set - pert_set)
    removed_in_vocab = [t for t in removed if t in vocab]
    added_in_vocab = [t for t in added if t in vocab]
    added_oov = [t for t in added if t not in vocab]
    flip_note = f"LABEL FLIP ({base_pred} -> {pert_pred})" if base_pred != pert_pred else f"No flip ({pert_pred})"

    if max_abs_shift < 1e-9:
        return (
            f"Exact 0.0000 shift ({pert_pred}): added OOV={added_oov or 'none'} "
            "with no in-vocab tokens added or removed, leaving the TF-IDF vector unchanged."
        )

    base_toks = base_cleaned.split()
    pert_toks = pert_cleaned.split()
    base_bgs = {f"{a} {b}" for a, b in zip(base_toks, base_toks[1:]) if f"{a} {b}" in vocab}
    pert_bgs = {f"{a} {b}" for a, b in zip(pert_toks, pert_toks[1:]) if f"{a} {b}" in vocab}
    lost_bgs = sorted(base_bgs - pert_bgs)
    gained_bgs = sorted(pert_bgs - base_bgs)

    if condition == "slang":
        parts = []
        if removed_in_vocab:
            parts.append(f"removed in-vocab={removed_in_vocab}")
        if added_in_vocab:
            parts.append(f"added in-vocab={added_in_vocab}")
        if added_oov:
            parts.append(f"OOV={added_oov}")
        if gained_bgs:
            parts.append(f"new bigrams={gained_bgs}")
        return f"{flip_note}, max |ΔP|={max_abs_shift:.4f}: slang " + ", ".join(parts) + "."
    if condition == "typos_stretching":
        parts = [f"dropped in-vocab={removed_in_vocab or 'none'}"]
        if added_in_vocab:
            parts.append(f"added rare in-vocab={added_in_vocab}")
        if added_oov:
            parts.append(f"OOV={added_oov}")
        match_phrase = "breaking unigram and bigram matches" if lost_bgs else "breaking unigram matches"
        return (
            f"{flip_note}, max |ΔP|={max_abs_shift:.4f}: typos "
            + ", ".join(parts)
            + f", {match_phrase}."
        )
    return f"{flip_note}, max |ΔP|={max_abs_shift:.4f}: cleaned tokens changed."


def run_exp3_perturbations(pipe: Any, vocab: Set[str]) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    # 10 clean base sentences paired with 4 controlled single-condition edits
    base_cases = [
        (1, "The flight was terrible and the service was awful.", "😡👎💀", "ngl the flight was mid and the service was deadass awful.", "The flight was terrrible and the servce was awfuul."),
        (2, "Thank you for the amazing flight and helpful crew!", "😊❤️🔥", "fr thank you for the fire flight and goated crew!", "Thank you for the amaazing fliiight and helpfull crew!"),
        (3, "My flight is delayed by three hours again.", "😤⏰", "lowkey my flight is delayed by three hours again no cap.", "My fliiight is delaaayed by threee hours again."),
        (4, "Great landing and smooth boarding experience today.", "✈️👏", "bussin landing and lowkey smooth boarding experience today.", "Greeat landing and smoooth boardng experience today."),
        (5, "They cancelled my ticket and offered no refund.", "🤬💸", "ngl they cancelled my ticket and offered no refund fr.", "They cancellled my tickett and offerred no refnd."),
        (6, "The cabin was clean and the staff were friendly.", "🌟👍", "lowkey the cabin was clean and the staff were friendly fr.", "The cabinn was cleaan and the staf were frendly."),
        (7, "Please confirm the departure gate for flight 210.", "🤔ℹ️", "yo ngl please confirm the departure gate for flight 210.", "Pleaze confrm the departuree gate for fliiight 210."),
        (8, "Worst customer service experience I have ever had.", "😡💩", "deadass worst customer service experience I have ever had.", "Worsst customr servce experience I have everr had."),
        (9, "Really love how comfortable the new seats are.", "😍💺", "fr really love how fire the new seats are no cap.", "Reallly luv how comfortble the neww seats are."),
        (10, "Flight arrives at 6 PM with no schedule changes.", "🕕✈️", "lowkey flight arrives at 6 PM with no schedule changes.", "Fliiight arrivs at 6 PM with no scheduule changs."),
    ]

    rows: List[Dict[str, Any]] = []
    for base_id, base_txt, emoji_suffix, slang_txt, typo_txt in base_cases:
        b_cl, b_pred, b_probs, _ = _predict_row(pipe, base_txt)
        variants = [
            ("emojis", f"{base_txt} {emoji_suffix}"),
            ("all_caps", base_txt.upper()),
            ("slang", slang_txt),
            ("typos_stretching", typo_txt),
        ]
        for cond, p_txt in variants:
            p_cl, p_pred, p_probs, _ = _predict_row(pipe, p_txt)
            shifts = p_probs - b_probs
            max_abs = float(np.max(np.abs(shifts)))
            flipped = p_pred != b_pred
            expl = _explain_perturbation(cond, b_cl, p_cl, b_pred, p_pred, max_abs, vocab)
            rows.append(
                {
                    "base_id": base_id,
                    "base_text": base_txt,
                    "condition": cond,
                    "perturbed_text": p_txt,
                    "base_cleaned": b_cl,
                    "perturbed_cleaned": p_cl,
                    "base_pred": b_pred,
                    "perturbed_pred": p_pred,
                    "label_flipped": flipped,
                    "base_prob_neg": round(float(b_probs[0]), 4),
                    "base_prob_neu": round(float(b_probs[1]), 4),
                    "base_prob_pos": round(float(b_probs[2]), 4),
                    "prob_shift_neg": 0.0 if abs(float(shifts[0])) < 1e-12 else round(float(shifts[0]), 4),
                    "prob_shift_neu": 0.0 if abs(float(shifts[1])) < 1e-12 else round(float(shifts[1]), 4),
                    "prob_shift_pos": 0.0 if abs(float(shifts[2])) < 1e-12 else round(float(shifts[2]), 4),
                    "max_abs_shift": 0.0 if max_abs < 1e-12 else round(max_abs, 4),
                    "explanation": expl,
                }
            )

    df = pd.DataFrame(rows)
    out_csv = OUTPUTS_DIR / "m6_exp3_perturbations.csv"
    df.to_csv(out_csv, index=False, encoding="utf-8")

    cond_order = ["emojis", "all_caps", "slang", "typos_stretching"]
    by_cond: Dict[str, Any] = {}
    for cond in cond_order:
        grp = df.loc[df["condition"] == cond]
        by_cond[cond] = {
            "pairs": int(len(grp)),
            "label_flips": int(grp["label_flipped"].sum()),
            "zero_shift_count": int((grp["max_abs_shift"] == 0.0).sum()),
            "mean_max_abs_shift": round(float(grp["max_abs_shift"].mean()), 4),
            "peak_max_abs_shift": round(float(grp["max_abs_shift"].max()), 4),
        }

    chart_path = OUTPUTS_DIR / "m6_perturbation_shifts.png"
    _plot_perturbation_chart(df, cond_order, by_cond, chart_path)

    summary = {
        "file": out_csv.relative_to(PROJECT_ROOT).as_posix(),
        "chart_file": chart_path.relative_to(PROJECT_ROOT).as_posix(),
        "base_sentences": len(base_cases),
        "total_pairs": int(len(df)),
        "total_label_flips": int(df["label_flipped"].sum()),
        "by_condition": by_cond,
    }
    return df, summary


def _plot_perturbation_chart(
    df: pd.DataFrame,
    cond_order: List[str],
    by_cond: Dict[str, Any],
    out_path: Path,
) -> None:
    pretty_names = {
        "emojis": "Add Emojis",
        "all_caps": "ALL CAPS",
        "slang": "Modern Slang",
        "typos_stretching": "Typos / Stretching",
    }
    labels = [pretty_names[c] for c in cond_order]
    means = [by_cond[c]["mean_max_abs_shift"] for c in cond_order]
    peaks = [by_cond[c]["peak_max_abs_shift"] for c in cond_order]
    flips = [by_cond[c]["label_flips"] for c in cond_order]

    fig, (ax_bar, ax_hm) = plt.subplots(
        1, 2, figsize=(14.0, 5.8), gridspec_kw={"width_ratios": [1.05, 1.25]}
    )

    # Left: Mean vs Peak |ΔP| by condition + flip count badge
    x = np.arange(len(cond_order))
    w = 0.36
    b1 = ax_bar.bar(x - w / 2, means, width=w, color=BLUE, label="Mean max |ΔP|")
    b2 = ax_bar.bar(x + w / 2, peaks, width=w, color=ORANGE, alpha=0.88, label="Peak max |ΔP|")
    ymax = max(0.25, max(peaks) * 1.28)
    ax_bar.set_ylim(0, ymax)
    ax_bar.set_xticks(x)
    ax_bar.set_xticklabels(labels, fontweight="bold", rotation=10)
    ax_bar.set_ylabel("Max Absolute Probability Shift |ΔP|")
    ax_bar.set_title("Impact by Perturbation Condition")
    ax_bar.legend(loc="upper left", fontsize=8.5, frameon=True, facecolor="white", edgecolor="#CFD6DF")

    for xi, (bar_m, bar_p, flp) in enumerate(zip(b1, b2, flips)):
        m_val = bar_m.get_height()
        p_val = bar_p.get_height()
        ax_bar.text(bar_m.get_x() + bar_m.get_width() / 2, m_val + ymax * 0.015, f"{m_val:.3f}", ha="center", va="bottom", fontsize=7.8, color="#222A33")
        ax_bar.text(bar_p.get_x() + bar_p.get_width() / 2, p_val + ymax * 0.015, f"{p_val:.3f}", ha="center", va="bottom", fontsize=7.8, color="#222A33")
        top_y = max(m_val, p_val) + ymax * 0.085
        ax_bar.text(
            xi,
            top_y,
            f"flips: {flp}/10",
            ha="center",
            va="bottom",
            fontsize=8.0,
            fontweight="bold",
            color=ORANGE if flp > 0 else SLATE,
        )

    # Right: Per-sentence signed ΔP(base_predicted_class) heatmap
    base_ids = sorted(df["base_id"].unique())
    col_map = {"negative": "prob_shift_neg", "neutral": "prob_shift_neu", "positive": "prob_shift_pos"}
    mat = np.zeros((len(base_ids), len(cond_order)), dtype=np.float64)
    flip_mask = np.zeros_like(mat, dtype=bool)
    row_labels: List[str] = []

    for r_i, bid in enumerate(base_ids):
        sub_b = df.loc[df["base_id"] == bid]
        b_pred = str(sub_b.iloc[0]["base_pred"])
        snippet = str(sub_b.iloc[0]["base_text"])
        row_labels.append(f"#{bid} ({b_pred[:3]}): {snippet[:26]}...")
        for c_i, cond in enumerate(cond_order):
            row = sub_b.loc[sub_b["condition"] == cond].iloc[0]
            mat[r_i, c_i] = float(row[col_map[b_pred]])
            flip_mask[r_i, c_i] = bool(row["label_flipped"])

    vabs = max(0.20, float(np.max(np.abs(mat))))
    im = ax_hm.imshow(mat, cmap="RdBu", vmin=-vabs, vmax=vabs, aspect="auto")
    ax_hm.set_xticks(np.arange(len(cond_order)))
    ax_hm.set_xticklabels(labels, fontweight="bold", rotation=10)
    ax_hm.set_yticks(np.arange(len(base_ids)))
    ax_hm.set_yticklabels(row_labels, fontsize=7.8)
    ax_hm.set_title("ΔP(Base Predicted Class) per Sentence (* = Flip)")
    ax_hm.grid(False)

    for r_i in range(len(base_ids)):
        for c_i in range(len(cond_order)):
            val = mat[r_i, c_i]
            txt = f"{val:+.3f}{'*' if flip_mask[r_i, c_i] else ''}"
            txt_color = "white" if abs(val) > vabs * 0.55 else "#1E252E"
            ax_hm.text(c_i, r_i, txt, ha="center", va="center", fontsize=7.6, fontweight="bold" if flip_mask[r_i, c_i] else "normal", color=txt_color)

    cbar = fig.colorbar(im, ax=ax_hm, fraction=0.046, pad=0.03)
    cbar.set_label("ΔP (perturbed − base)", fontsize=8.8)
    cbar.ax.tick_params(labelsize=8.0)

    fig.suptitle(
        "Module 6 — Controlled Single-Condition Perturbation Analysis (10 Base Posts × 4 Conditions)",
        fontsize=13.5,
        fontweight="bold",
        y=0.98,
    )
    # Build footnote dynamically so numbers never go stale if the model is retrained
    best_diff = -1.0
    ex_note = ""
    short_cls = {"negative": "neg", "neutral": "neu", "positive": "pos"}
    for _, row in df.iterrows():
        b_cls = str(row["base_pred"])
        b_shift = float(row[col_map[b_cls]])
        shifts_all = {cls: float(row[col]) for cls, col in col_map.items()}
        peak_cls = max(shifts_all, key=lambda c: abs(shifts_all[c]))
        peak_shift = shifts_all[peak_cls]
        diff = abs(peak_shift) - abs(b_shift)
        if peak_cls != b_cls and diff > best_diff:
            best_diff = diff
            cond_short = pretty_names.get(str(row["condition"]), str(row["condition"])).lower()
            ex_note = (
                f", e.g. #{int(row['base_id'])} {cond_short}: "
                f"{peak_shift:+.3f} {short_cls[peak_cls]} vs {b_shift:+.3f} {short_cls[b_cls]}"
            )
    fig.text(
        0.5,
        0.012,
        f"Left: max |ΔP| across all 3 classes · Right: signed ΔP for the base predicted class (may differ when another class peaks{ex_note}).".replace("-", "−"),
        ha="center",
        va="bottom",
        fontsize=8.2,
        color=SLATE,
    )
    fig.tight_layout(rect=[0, 0.038, 1, 0.93], w_pad=2.2)
    fig.savefig(out_path, dpi=DPI)
    plt.close(fig)


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    configure_style()
    ensure_dirs()

    pipe = joblib.load(MODEL_PATH)
    vocab = set(str(k) for k in pipe.named_steps["tfidf"].vocabulary_.keys())
    empty_probs = pipe.predict_proba([""])[0]
    classes = [str(c) for c in pipe.classes_]

    m4_path = OUTPUTS_DIR / "m4_metrics.json"
    if not m4_path.exists():
        raise FileNotFoundError(f"Missing {m4_path}. Run src/module4_eval.py first.")
    m4_metrics = json.loads(m4_path.read_text(encoding="utf-8"))
    test_acc = float(m4_metrics["test_metrics"]["accuracy"])
    test_macro_f1 = float(m4_metrics["test_metrics"]["macro_f1"])

    exp1_df, exp1_sum = run_exp1_unexpected(pipe, vocab)
    exp1_sum["empty_vector_baseline_probs"] = {
        cls_name: round(float(prob), 4) for cls_name, prob in zip(classes, empty_probs)
    }
    exp2_df, exp2_sum = run_exp2_realworld(pipe, vocab, test_acc, test_macro_f1)
    exp3_df, exp3_sum = run_exp3_perturbations(pipe, vocab)

    failed_cats = [
        f"{cat} ({stats['matched']}/{stats['total']})"
        for cat, stats in exp1_sum["by_category"].items()
        if stats["matched"] < stats["total"]
    ]
    slang_flips = exp3_sum["by_condition"]["slang"]["label_flips"]
    typo_flips = exp3_sum["by_condition"]["typos_stretching"]["label_flips"]
    slang_lbl = "1 flip" if slang_flips == 1 else f"{slang_flips} flips"
    typo_lbl = "1 flip" if typo_flips == 1 else f"{typo_flips} flips"

    summary = {
        "module": "Module 6 — AI Exploration Experiment",
        "model_path": MODEL_PATH.relative_to(PROJECT_ROOT).as_posix(),
        "exp1_unexpected": exp1_sum,
        "exp2_realworld": exp2_sum,
        "exp3_perturbations": exp3_sum,
        "key_takeaways": [
            (
                f"Experiment 1 (OOD/Unexpected): {exp1_sum['matched_intuition']}/{exp1_sum['total_cases']} "
                f"({exp1_sum['agreement_rate_pct']}%) matched human intuition; misses clustered in "
                f"{', '.join(failed_cats)}. Sarcasm matched "
                f"{exp1_sum['by_category']['Sarcasm']['matched']}/{exp1_sum['by_category']['Sarcasm']['total']} "
                "via negative complaint cues rather than irony understanding, and empty/all-OOV inputs fell back to the neutral-leaning fitted intercept."
            ),
            (
                f"Experiment 2 (Real-world domain shift): {exp2_sum['correct']}/{exp2_sum['total_sentences']} "
                f"({exp2_sum['realworld_accuracy'] * 100:.2f}%) vs held-out airline test accuracy "
                f"{test_acc * 100:.2f}% (delta {exp2_sum['accuracy_delta_vs_test'] * 100:+.2f} pts)."
            ),
            (
                f"Experiment 3 (Perturbations): emojis ({exp3_sum['by_condition']['emojis']['zero_shift_count']}/10 exact zero shift) "
                f"and ALL CAPS ({exp3_sum['by_condition']['all_caps']['zero_shift_count']}/10 exact zero shift) are completely "
                f"ignored by clean_text(), whereas slang ({slang_lbl}) and typos/stretching ({typo_lbl}) shift predictions "
                "via vocabulary replacement, OOV loss, and unintended cue tokens (e.g., 'no' in 'no cap')."
            ),
            "Concrete upgrades: (1) map emojis/emoticons to sentiment tokens before stripping, (2) add character n-grams (3-5) to handle typos and stretched words, (3) fine-tune a compact transformer (e.g., Twitter-RoBERTa) for sarcasm and cross-domain generalization.",
        ],
    }
    summary_path = OUTPUTS_DIR / "m6_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print(
        f"[module6] Exp1 Unexpected : {exp1_sum['matched_intuition']}/{exp1_sum['total_cases']} "
        f"({exp1_sum['agreement_rate_pct']}%) matched intuition"
    )
    print(
        f"[module6] Exp2 Real-world : {exp2_sum['correct']}/{exp2_sum['total_sentences']} "
        f"({exp2_sum['realworld_accuracy'] * 100:.2f}%) vs test {test_acc * 100:.2f}% "
        f"(delta {exp2_sum['accuracy_delta_vs_test'] * 100:+.2f} pts)"
    )
    for cond, stats in exp3_sum["by_condition"].items():
        print(
            f"[module6] Exp3 {cond:16s}: flips={stats['label_flips']:2d}/10 | "
            f"zero_shift={stats['zero_shift_count']:2d}/10 | "
            f"mean_max_|dP|={stats['mean_max_abs_shift']:.4f} | "
            f"peak={stats['peak_max_abs_shift']:.4f}"
        )
    for rel in (exp1_sum["file"], exp2_sum["file"], exp3_sum["file"], exp3_sum["chart_file"], summary_path.relative_to(PROJECT_ROOT).as_posix()):
        p = PROJECT_ROOT / rel
        print(f"[module6] Wrote {rel} ({p.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
