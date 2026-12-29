"""Phase 2 — Module 1: Exploration & Exploratory Data Analysis (Textual Data).

Reads the full raw dataset (data/Tweets.csv, or fallback CSV if present) and
produces:
  - outputs/m1_dataset_summary.json
  - outputs/m1_eda_summary.json
  - outputs/m1_class_dist.png
  - outputs/m1_word_freq.png
  - outputs/m1_stopwords.png
  - outputs/m1_length_dist.png
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    FALLBACK_DATA_PATH,
    FALLBACK_DATASET_INFO,
    LABEL_ORDER,
    METADATA_PATH,
    OUTPUTS_DIR,
    PRIMARY_DATASET_INFO,
    RANDOM_STATE,
    RAW_DATA_PATH,
    ensure_dirs,
)
from src.preprocessing import (
    NEGATION_WORDS,
    clean_text,
    count_social_artifacts,
    extract_stopwords,
    tokenize_raw,
)

# Colorblind-friendly Okabe-Ito palette
SENTIMENT_COLORS = {
    "negative": "#D55E00",
    "neutral": "#0072B2",
    "positive": "#009E73",
}
ACCENT_BLUE = "#0072B2"
ACCENT_SKY = "#56B4E9"
ACCENT_SLATE = "#5F6B7A"
ACCENT_GOLD = "#E69F00"
DPI = 200

COLUMN_DESCRIPTIONS = {
    "tweet_id": "Unique identifier for the tweet (string to preserve 64-bit integer precision).",
    "airline_sentiment": "Target sentiment label: negative, neutral, or positive.",
    "airline_sentiment_confidence": "Crowdflower annotator agreement confidence score in [0, 1].",
    "negativereason": "Fine-grained complaint category for negative tweets (e.g., Late Flight).",
    "negativereason_confidence": "Annotator confidence for the assigned negative reason.",
    "airline": "US airline mentioned in the tweet (6 airlines).",
    "airline_sentiment_gold": "Gold-standard sentiment label used for annotator QA (mostly sparse).",
    "name": "Twitter handle of the tweet author.",
    "negativereason_gold": "Gold-standard negative reason (mostly sparse).",
    "retweet_count": "Number of times the tweet was retweeted.",
    "text": "Raw tweet text content (primary textual input feature).",
    "tweet_coord": "Latitude/longitude coordinates when geotagged (mostly sparse).",
    "tweet_created": "Original post timestamp used as event-time during stream replay.",
    "tweet_location": "Free-text user profile location (partially missing/noisy).",
    "user_timezone": "User-reported timezone (partially missing).",
}


def configure_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "#FAFBFD",
            "axes.edgecolor": "#CFD6DF",
            "axes.linewidth": 0.9,
            "axes.grid": True,
            "grid.color": "#E3E8EF",
            "grid.linewidth": 0.7,
            "axes.axisbelow": True,
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.5,
            "xtick.labelsize": 9.2,
            "ytick.labelsize": 9.2,
        }
    )


def _to_str_series(series: pd.Series, default: str = "") -> pd.Series:
    return series.astype(object).fillna(default).astype(str)


def load_raw_dataset() -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """Return (raw_df, normalized_df, source_meta)."""
    ensure_dirs()
    saved_meta: Dict[str, Any] = {}
    if METADATA_PATH.exists():
        saved_meta = json.loads(METADATA_PATH.read_text(encoding="utf-8"))

    if RAW_DATA_PATH.exists():
        raw_path = RAW_DATA_PATH
        base_info = dict(PRIMARY_DATASET_INFO)
        timestamps_real = True
    elif FALLBACK_DATA_PATH.exists():
        raw_path = FALLBACK_DATA_PATH
        base_info = dict(FALLBACK_DATASET_INFO)
        timestamps_real = False
    else:
        raise FileNotFoundError(
            f"No dataset found at {RAW_DATA_PATH} or {FALLBACK_DATA_PATH}. "
            "Run src/download_data.py first."
        )

    df_raw = pd.read_csv(raw_path, encoding="utf-8", dtype={"tweet_id": str, "record_id": str})

    if "airline_sentiment" in df_raw.columns:
        df = pd.DataFrame(
            {
                "record_id": _to_str_series(df_raw["tweet_id"]),
                "text": _to_str_series(df_raw["text"]),
                "label": _to_str_series(df_raw["airline_sentiment"]).str.strip().str.lower(),
                "event_time": _to_str_series(df_raw["tweet_created"]),
                "airline": _to_str_series(df_raw["airline"], "unknown"),
                "negativereason": _to_str_series(df_raw["negativereason"]),
                "sentiment_confidence": pd.to_numeric(
                    df_raw["airline_sentiment_confidence"], errors="coerce"
                ),
                "retweet_count": pd.to_numeric(
                    df_raw["retweet_count"], errors="coerce"
                ).fillna(0).astype(int),
            }
        )
        has_airline = True
        has_neg_reason = True
    elif {"text", "label"}.issubset(df_raw.columns):
        df = pd.DataFrame(
            {
                "record_id": (
                    _to_str_series(df_raw["record_id"])
                    if "record_id" in df_raw.columns
                    else pd.Series([f"rec_{i}" for i in range(len(df_raw))])
                ),
                "text": _to_str_series(df_raw["text"]),
                "label": _to_str_series(df_raw["label"]).str.strip().str.lower(),
                "event_time": (
                    _to_str_series(df_raw["tweet_created"])
                    if "tweet_created" in df_raw.columns
                    else (
                        _to_str_series(df_raw["event_time"])
                        if "event_time" in df_raw.columns
                        else pd.Series([""] * len(df_raw))
                    )
                ),
                "airline": pd.Series(["general"] * len(df_raw)),
                "negativereason": pd.Series([""] * len(df_raw)),
                "sentiment_confidence": pd.Series([np.nan] * len(df_raw)),
                "retweet_count": pd.Series([0] * len(df_raw)),
            }
        )
        has_airline = False
        has_neg_reason = False
    else:
        raise ValueError(f"Unrecognized dataset columns in {raw_path}: {list(df_raw.columns)}")

    dataset_meta = saved_meta.get("dataset", {})
    source_meta = {
        **base_info,
        "raw_file": raw_path.relative_to(PROJECT_ROOT).as_posix(),
        "download_url": dataset_meta.get("download_url", "local file"),
        "sha256": dataset_meta.get("sha256", ""),
        "timestamps_are_real": bool(dataset_meta.get("timestamps_are_real", timestamps_real)),
        "clean_unique_row_count": dataset_meta.get("clean_row_count"),
        "removed_duplicate_rows": dataset_meta.get("removed_duplicate_rows"),
        "duplicate_id_count": dataset_meta.get("duplicate_id_count"),
        "duplicate_text_count": dataset_meta.get("duplicate_text_count"),
        "has_airline": has_airline,
        "has_neg_reason": has_neg_reason,
    }
    return df_raw, df, source_meta


def compute_length_stats(values: pd.Series) -> Dict[str, float]:
    arr = values.to_numpy(dtype=float)
    return {
        "min": int(np.min(arr)),
        "p25": round(float(np.percentile(arr, 25)), 2),
        "median": round(float(np.median(arr)), 2),
        "mean": round(float(np.mean(arr)), 2),
        "std": round(float(np.std(arr)), 2),
        "p95": round(float(np.percentile(arr, 95)), 2),
        "max": int(np.max(arr)),
    }


def build_dataset_summary(
    df_raw: pd.DataFrame, df: pd.DataFrame, source_meta: Dict[str, Any]
) -> Tuple[Dict[str, Any], pd.Series]:
    total_rows = int(len(df_raw))
    missing_values: Dict[str, Dict[str, Any]] = {}
    for col in df_raw.columns:
        null_count = int(df_raw[col].isna().sum())
        missing_values[col] = {
            "missing_count": null_count,
            "missing_pct": round(100.0 * null_count / total_rows, 2),
        }

    # Class distribution
    counts = df["label"].value_counts().reindex(LABEL_ORDER, fill_value=0)
    class_dist = {
        lbl: {
            "count": int(counts[lbl]),
            "pct": round(100.0 * int(counts[lbl]) / len(df), 2),
        }
        for lbl in LABEL_ORDER
    }

    # Timestamps (event-time)
    parsed_ts = pd.to_datetime(df["event_time"], utc=True, errors="coerce")
    valid_ts = parsed_ts.dropna()
    if len(valid_ts) > 0:
        min_ts = valid_ts.min()
        max_ts = valid_ts.max()
        span_days = round((max_ts - min_ts).total_seconds() / 86400.0, 2)
        ts_summary: Dict[str, Any] = {
            "timestamps_are_real": source_meta["timestamps_are_real"],
            "valid_count": int(len(valid_ts)),
            "unparseable_count": int(len(parsed_ts) - len(valid_ts)),
            "min_utc": min_ts.isoformat(),
            "max_utc": max_ts.isoformat(),
            "span_days": span_days,
        }
    else:
        ts_summary = {
            "timestamps_are_real": False,
            "valid_count": 0,
            "unparseable_count": int(len(parsed_ts)),
            "min_utc": None,
            "max_utc": None,
            "span_days": 0.0,
        }

    # Airline breakdown
    airline_breakdown: Dict[str, Any] = {}
    if source_meta["has_airline"]:
        cross = pd.crosstab(df["airline"], df["label"]).reindex(columns=LABEL_ORDER, fill_value=0)
        cross["total"] = cross.sum(axis=1)
        cross = cross.sort_values("total", ascending=False)
        for airline_name, row in cross.iterrows():
            tot = int(row["total"])
            airline_breakdown[str(airline_name)] = {
                "total": tot,
                "negative": int(row["negative"]),
                "neutral": int(row["neutral"]),
                "positive": int(row["positive"]),
                "negative_pct": round(100.0 * int(row["negative"]) / tot, 2),
            }

    # Negative reasons
    neg_reason_counts: Dict[str, Dict[str, Any]] = {}
    if source_meta["has_neg_reason"]:
        neg_df = df.loc[df["label"] == "negative"]
        reasons = neg_df["negativereason"].str.strip()
        reasons = reasons[reasons != ""]
        for reason, cnt in reasons.value_counts().items():
            neg_reason_counts[str(reason)] = {
                "count": int(cnt),
                "pct_of_negative": round(100.0 * int(cnt) / len(neg_df), 2),
            }

    # Retweet and confidence stats
    retweets = df["retweet_count"]
    conf_valid = df["sentiment_confidence"].dropna()
    summary: Dict[str, Any] = {
        "dataset_name": source_meta["name"],
        "source_url": source_meta["official_source_url"],
        "download_url": source_meta["download_url"],
        "raw_file": source_meta["raw_file"],
        "sha256": source_meta["sha256"],
        "modality": source_meta["modality"],
        "problem_domain": "Real-time brand & customer-feedback social media monitoring",
        "dataset_domain": source_meta["domain"],
        "total_records_raw": total_rows,
        "clean_unique_records_in_splits": source_meta["clean_unique_row_count"],
        "duplicate_id_count_raw": source_meta["duplicate_id_count"],
        "duplicate_text_count_raw": source_meta["duplicate_text_count"],
        "removed_duplicate_rows_for_splits": source_meta["removed_duplicate_rows"],
        "column_count": int(len(df_raw.columns)),
        "key_features": {
            col: COLUMN_DESCRIPTIONS.get(col, "Dataset attribute.")
            for col in df_raw.columns
        },
        "missing_values": missing_values,
        "class_distribution": class_dist,
        "airline_breakdown": airline_breakdown,
        "negative_reason_counts": neg_reason_counts,
        "timestamp_range": ts_summary,
        "retweet_stats": {
            "min": int(retweets.min()),
            "median": round(float(retweets.median()), 2),
            "mean": round(float(retweets.mean()), 2),
            "p95": round(float(np.percentile(retweets, 95)), 2),
            "max": int(retweets.max()),
            "nonzero_count": int((retweets > 0).sum()),
            "nonzero_pct": round(100.0 * int((retweets > 0).sum()) / len(df), 2),
        },
        "annotator_confidence_stats": (
            {
                "mean": round(float(conf_valid.mean()), 4),
                "median": round(float(conf_valid.median()), 4),
                "min": round(float(conf_valid.min()), 4),
                "max": round(float(conf_valid.max()), 4),
                "exact_1_0_count": int((conf_valid == 1.0).sum()),
                "exact_1_0_pct": round(100.0 * int((conf_valid == 1.0).sum()) / len(conf_valid), 2),
            }
            if len(conf_valid) > 0
            else {}
        ),
        "note": (
            "Module 1 EDA runs on the full raw dataset to capture real-world noise, "
            "missingness, and duplicates before the deduplicated train/val/test splits."
        ),
    }
    return summary, parsed_ts


def select_representative_samples(df: pd.DataFrame, per_class: int = 3) -> List[Dict[str, Any]]:
    """Select deterministic, informative sample tweets per class for sentence analysis."""
    rng = np.random.default_rng(RANDOM_STATE)
    samples: List[Dict[str, Any]] = []
    seen_texts = set()

    for label in LABEL_ORDER:
        subset = df.loc[df["label"] == label].copy()
        subset["char_len"] = subset["text"].str.len()
        subset["clean"] = subset["cleaned_text"]
        subset["artifact_score"] = subset["text"].map(
            lambda t: sum(1 for v in count_social_artifacts(t).values() if v > 0)
        )
        # Prefer readable mid-length tweets with multiple social artifacts and clean content
        candidates = subset.loc[
            subset["char_len"].between(65, 145)
            & subset["clean"].str.len().ge(15)
            & subset["artifact_score"].ge(2)
        ]
        if len(candidates) < per_class:
            candidates = subset.loc[subset["clean"].str.len().ge(10)]
        if len(candidates) < per_class:
            candidates = subset

        # Score to ensure variety (at least one tweet with negation or URL/hashtag)
        indices = candidates.index.to_numpy(copy=True)
        chosen: List[int] = []
        shuffled = rng.permutation(indices)
        for idx in shuffled:
            row = df.loc[idx]
            txt = row["text"]
            if txt in seen_texts:
                continue
            chosen.append(int(idx))
            seen_texts.add(txt)
            if len(chosen) >= per_class:
                break

        for idx in chosen:
            row = df.loc[idx]
            raw = str(row["text"])
            raw_tokens = tokenize_raw(raw)
            sw = extract_stopwords(raw)
            preserved_neg = [tok for tok in raw_tokens if tok in NEGATION_WORDS]
            cleaned = str(row["cleaned_text"])
            samples.append(
                {
                    "record_id": str(row["record_id"]),
                    "label": label,
                    "airline": str(row["airline"]),
                    "raw_text": raw,
                    "char_count": len(raw),
                    "whitespace_word_count": len(raw.split()),
                    "raw_token_count": len(raw_tokens),
                    "cleaned_token_count": len(cleaned.split()) if cleaned else 0,
                    "detected_stopwords": sw,
                    "preserved_negations": preserved_neg,
                    "social_artifacts": count_social_artifacts(raw),
                    "cleaned_text": cleaned,
                }
            )
    return samples


def build_eda_summary(df: pd.DataFrame) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Compute all 4 required Text EDA analyses and return (json_summary, plot_data)."""
    raw_texts = df["text"].tolist()
    labels = df["label"].tolist()

    df = df.copy()
    raw_token_lists = [tokenize_raw(t) for t in raw_texts]
    cleaned_texts = [clean_text(t) for t in raw_texts]
    cleaned_token_lists = [ct.split() if ct else [] for ct in cleaned_texts]
    df["cleaned_text"] = cleaned_texts
    df["char_len"] = df["text"].str.len()
    df["word_count"] = df["text"].str.split().str.len()
    df["raw_token_count"] = [len(toks) for toks in raw_token_lists]
    df["cleaned_token_count"] = [len(toks) for toks in cleaned_token_lists]

    # 1. Word frequency extraction (cleaned tokens, excluding MODEL_STOPWORDS)
    overall_words: Counter[str] = Counter()
    class_words: Dict[str, Counter[str]] = {lbl: Counter() for lbl in LABEL_ORDER}
    for lbl, toks in zip(labels, cleaned_token_lists):
        overall_words.update(toks)
        if lbl in class_words:
            class_words[lbl].update(toks)

    total_cleaned_tokens = int(sum(overall_words.values()))
    top_20_overall = [
        {
            "word": word,
            "count": int(cnt),
            "pct_of_cleaned_tokens": round(100.0 * cnt / total_cleaned_tokens, 2),
        }
        for word, cnt in overall_words.most_common(20)
    ]
    top_10_by_class = {}
    for lbl in LABEL_ORDER:
        cls_total = max(1, sum(class_words[lbl].values()))
        top_10_by_class[lbl] = [
            {
                "word": word,
                "count": int(cnt),
                "pct_of_class_tokens": round(100.0 * cnt / cls_total, 2),
            }
            for word, cnt in class_words[lbl].most_common(10)
        ]

    empty_after_clean = int(sum(1 for toks in cleaned_token_lists if not toks))

    # 2. Stopword identification (full standard English STOPWORDS on raw tweets)
    total_raw_tokens = int(sum(len(toks) for toks in raw_token_lists))
    stopword_counter: Counter[str] = Counter()
    negation_counter: Counter[str] = Counter()
    for text, toks in zip(raw_texts, raw_token_lists):
        sw_list = extract_stopwords(text)
        stopword_counter.update(sw_list)
        negation_counter.update(tok for tok in toks if tok in NEGATION_WORDS)

    total_stopwords = int(sum(stopword_counter.values()))
    total_negations_kept = int(sum(negation_counter.values()))
    standard_stopwords_removed = total_stopwords - sum(
        cnt for word, cnt in stopword_counter.items() if word in NEGATION_WORDS
    )
    content_tokens_excl_all_sw = total_raw_tokens - total_stopwords

    top_20_stopwords = [
        {
            "word": word,
            "count": int(cnt),
            "pct_of_all_tokens": round(100.0 * cnt / total_raw_tokens, 2),
            "pct_of_stopwords": round(100.0 * cnt / total_stopwords, 2),
            "kept_in_model_cleaner": word in NEGATION_WORDS,
        }
        for word, cnt in stopword_counter.most_common(20)
    ]

    # 3. Sample sentence analysis (3 representative tweets per class)
    samples = select_representative_samples(df, per_class=3)

    # 4. Text length distribution
    char_stats = {
        "overall": compute_length_stats(df["char_len"]),
        "by_class": {
            lbl: compute_length_stats(df.loc[df["label"] == lbl, "char_len"])
            for lbl in LABEL_ORDER
        },
    }
    word_stats = {
        "overall": compute_length_stats(df["word_count"]),
        "by_class": {
            lbl: compute_length_stats(df.loc[df["label"] == lbl, "word_count"])
            for lbl in LABEL_ORDER
        },
    }
    cleaned_len_stats = {
        "overall": compute_length_stats(df["cleaned_token_count"]),
        "by_class": {
            lbl: compute_length_stats(df.loc[df["label"] == lbl, "cleaned_token_count"])
            for lbl in LABEL_ORDER
        },
    }

    # Social artifact prevalence
    artifact_rows = [count_social_artifacts(t) for t in raw_texts]
    artifact_keys = ("urls", "mentions", "hashtags", "digits", "non_ascii_chars")
    artifact_summary = {
        key: {
            "total_occurrences": int(sum(r[key] for r in artifact_rows)),
            "tweets_containing_count": int(sum(1 for r in artifact_rows if r[key] > 0)),
            "tweets_containing_pct": round(
                100.0 * sum(1 for r in artifact_rows if r[key] > 0) / len(raw_texts), 2
            ),
        }
        for key in artifact_keys
    }

    eda_summary: Dict[str, Any] = {
        "modality": "Textual Data",
        "records_analyzed": int(len(df)),
        "word_frequency": {
            "total_cleaned_tokens": total_cleaned_tokens,
            "unique_cleaned_vocab_size": int(len(overall_words)),
            "empty_after_cleaning_count": empty_after_clean,
            "top_20_overall": top_20_overall,
            "top_10_by_class": top_10_by_class,
        },
        "stopword_analysis": {
            "total_raw_tokens": total_raw_tokens,
            "total_standard_stopwords": total_stopwords,
            "stopword_pct_of_raw_tokens": round(100.0 * total_stopwords / total_raw_tokens, 2),
            "unique_stopwords_found": int(len(stopword_counter)),
            "negation_stopwords_preserved_total": int(total_stopwords - standard_stopwords_removed),
            "preserved_negation_tokens_total": total_negations_kept,
            "preserved_negation_pct_of_raw_tokens": round(
                100.0 * total_negations_kept / total_raw_tokens, 2
            ),
            "note": (
                "Standard stopwords are reported using the full STOPWORDS list for EDA. "
                "For modeling, negation terms (e.g., not, no, never) are preserved in "
                "MODEL_STOPWORDS so sentiment polarity is not inverted. "
                "negation_stopwords_preserved_total counts negations inside STOPWORDS "
                "(e.g., not, no, nor); preserved_negation_tokens_total also includes "
                "non-stopword negations (e.g., never, nothing, without)."
            ),
            "top_20_stopwords": top_20_stopwords,
            "top_10_negations": [
                {"word": w, "count": int(c)} for w, c in negation_counter.most_common(10)
            ],
        },
        "sample_sentence_analysis": samples,
        "text_length_distribution": {
            "raw_char_length": char_stats,
            "raw_word_count": word_stats,
            "cleaned_token_count": cleaned_len_stats,
        },
        "social_artifacts": artifact_summary,
    }

    plot_data = {
        "df": df,
        "top_20_overall": top_20_overall,
        "top_10_by_class": top_10_by_class,
        "top_20_stopwords": top_20_stopwords,
        "token_composition": {
            "Standard Stopwords\n(Removed)": int(standard_stopwords_removed),
            "Negation Stopwords\n(Preserved)": int(total_stopwords - standard_stopwords_removed),
            "Content Tokens": int(content_tokens_excl_all_sw),
        },
    }
    return eda_summary, plot_data


def _add_bar_labels(ax: plt.Axes, bars: Any, fmt: str = "{:,.0f}", pad: float = 0.015) -> None:
    x_min, x_max = ax.get_xlim()
    offset = (x_max - x_min) * pad
    for bar in bars:
        width = bar.get_width()
        ax.text(
            width + offset,
            bar.get_y() + bar.get_height() / 2,
            fmt.format(width),
            va="center",
            ha="left",
            fontsize=8.3,
            color="#2B3440",
        )


def plot_class_distribution(
    df: pd.DataFrame,
    parsed_ts: pd.Series,
    source_meta: Dict[str, Any],
    out_path: Path,
) -> None:
    has_rich = source_meta["has_airline"] and source_meta["has_neg_reason"]
    if has_rich:
        fig, axes = plt.subplots(2, 2, figsize=(14.5, 9.6))
        ax_cls, ax_air, ax_neg, ax_time = axes.flat
    else:
        fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.2))
        ax_cls, ax_time = axes.flat

    # Panel 1: Overall sentiment distribution
    counts = df["label"].value_counts().reindex(LABEL_ORDER, fill_value=0)
    colors = [SENTIMENT_COLORS[lbl] for lbl in LABEL_ORDER]
    x_pos = np.arange(len(LABEL_ORDER))
    bars = ax_cls.bar(x_pos, counts.values, color=colors, width=0.6, edgecolor="white", linewidth=0.8)
    ax_cls.set_xticks(x_pos)
    ax_cls.set_xticklabels([lbl.title() for lbl in LABEL_ORDER], fontweight="bold")
    ax_cls.set_ylabel("Number of Tweets")
    ax_cls.set_title("Overall Sentiment Class Distribution")
    ax_cls.set_ylim(0, counts.max() * 1.18)
    for bar, val in zip(bars, counts.values):
        pct = 100.0 * val / len(df)
        ax_cls.text(
            bar.get_x() + bar.get_width() / 2,
            val + counts.max() * 0.025,
            f"{val:,}\n({pct:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=9.2,
            fontweight="bold",
            color="#222A33",
        )

    if has_rich:
        # Panel 2: Stacked sentiment percentage by airline
        cross = pd.crosstab(df["airline"], df["label"]).reindex(columns=LABEL_ORDER, fill_value=0)
        cross["total"] = cross.sum(axis=1)
        cross = cross.sort_values("total", ascending=True)
        pct_df = cross[LABEL_ORDER].div(cross["total"], axis=0) * 100.0
        left = np.zeros(len(cross))
        for lbl in LABEL_ORDER:
            vals = pct_df[lbl].to_numpy()
            ax_air.barh(
                cross.index,
                vals,
                left=left,
                color=SENTIMENT_COLORS[lbl],
                edgecolor="white",
                linewidth=0.6,
                label=lbl.title(),
            )
            for y_i, (l_val, v) in enumerate(zip(left, vals)):
                if v >= 8.0:
                    ax_air.text(
                        l_val + v / 2,
                        y_i,
                        f"{v:.0f}%",
                        ha="center",
                        va="center",
                        color="white",
                        fontsize=8.2,
                        fontweight="bold",
                    )
            left += vals
        ax_air.set_xlim(0, 100)
        ax_air.set_xlabel("Share of Tweets (%)")
        ax_air.set_title("Sentiment Breakdown by Airline")
        ax_air.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=3, frameon=False)
        for y_i, tot in enumerate(cross["total"].to_numpy()):
            ax_air.text(101.0, y_i, f"n={tot:,}", va="center", ha="left", fontsize=8.0, color="#4A5563")
        ax_air.set_xlim(0, 114)

        # Panel 3: Negative reasons
        neg_reasons = (
            df.loc[df["label"] == "negative", "negativereason"]
            .str.strip()
        )
        neg_reasons = neg_reasons[neg_reasons != ""].value_counts().sort_values(ascending=True)
        rbars = ax_neg.barh(
            neg_reasons.index,
            neg_reasons.values,
            color=SENTIMENT_COLORS["negative"],
            alpha=0.9,
            edgecolor="white",
            linewidth=0.6,
        )
        ax_neg.set_xlim(0, neg_reasons.max() * 1.18)
        _add_bar_labels(ax_neg, rbars)
        ax_neg.set_xlabel("Number of Negative Tweets")
        ax_neg.set_title("Reported Reasons for Negative Sentiment")

    # Panel 4: Event-time daily tweet volume stacked by sentiment
    valid_mask = parsed_ts.notna()
    if valid_mask.any():
        ts_df = pd.DataFrame(
            {"date": parsed_ts[valid_mask].dt.floor("D"), "label": df.loc[valid_mask, "label"]}
        )
        daily = pd.crosstab(ts_df["date"], ts_df["label"]).reindex(columns=LABEL_ORDER, fill_value=0)
        date_labels = [d.strftime("%b %d") for d in daily.index]
        x_d = np.arange(len(daily))
        bottom = np.zeros(len(daily))
        for lbl in LABEL_ORDER:
            vals = daily[lbl].to_numpy()
            ax_time.bar(
                x_d,
                vals,
                bottom=bottom,
                color=SENTIMENT_COLORS[lbl],
                edgecolor="white",
                linewidth=0.5,
                label=lbl.title(),
                width=0.72,
            )
            bottom += vals
        ax_time.set_xticks(x_d)
        ax_time.set_xticklabels(date_labels, rotation=25, ha="right")
        ax_time.set_ylabel("Tweets per Day (UTC)")
        ax_time.set_title("Daily Tweet Volume (Event-Time Stream)")
        ax_time.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#CFD6DF", fontsize=8.5)
    else:
        ax_time.text(0.5, 0.5, "No valid timestamps available", ha="center", va="center")
        ax_time.set_title("Event-Time Distribution")

    fig.suptitle(
        f"Module 1 EDA — Class, Airline, Reason & Event-Time Overview ({len(df):,} Raw Tweets)",
        fontsize=14.5,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=[0, 0.02, 1, 0.945], h_pad=2.6, w_pad=2.2)
    fig.savefig(out_path, dpi=DPI)
    plt.close(fig)


def plot_word_frequencies(plot_data: Dict[str, Any], out_path: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(14.5, 10.2))

    # Top-left: Top 20 cleaned words overall
    ax = axes[0, 0]
    items = list(reversed(plot_data["top_20_overall"]))
    words = [d["word"] for d in items]
    counts = [d["count"] for d in items]
    bars = ax.barh(words, counts, color=ACCENT_SLATE, edgecolor="white", linewidth=0.5)
    ax.set_xlim(0, max(counts) * 1.18)
    _add_bar_labels(ax, bars)
    ax.set_xlabel("Frequency")
    ax.set_title("Top 20 Cleaned Tokens Overall")

    # Remaining 3 panels: Top 10 per class
    positions = [(0, 1, "negative"), (1, 0, "neutral"), (1, 1, "positive")]
    for r, c, lbl in positions:
        ax_c = axes[r, c]
        cls_items = list(reversed(plot_data["top_10_by_class"][lbl]))
        c_words = [d["word"] for d in cls_items]
        c_counts = [d["count"] for d in cls_items]
        cbars = ax_c.barh(
            c_words,
            c_counts,
            color=SENTIMENT_COLORS[lbl],
            alpha=0.9,
            edgecolor="white",
            linewidth=0.6,
        )
        ax_c.set_xlim(0, max(c_counts) * 1.19)
        _add_bar_labels(ax_c, cbars)
        ax_c.set_xlabel("Frequency")
        ax_c.set_title(f"Top 10 Cleaned Tokens — {lbl.title()} Tweets")

    fig.suptitle(
        "Module 1 EDA — Word Frequency Extraction (After Noise Removal & Lemmatization)",
        fontsize=14.5,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=[0, 0.01, 1, 0.945], h_pad=2.4, w_pad=2.2)
    fig.savefig(out_path, dpi=DPI)
    plt.close(fig)


def plot_stopwords(plot_data: Dict[str, Any], out_path: Path) -> None:
    fig, (ax_bar, ax_comp) = plt.subplots(
        1, 2, figsize=(14.0, 6.6), gridspec_kw={"width_ratios": [1.55, 1.0]}
    )

    items = list(reversed(plot_data["top_20_stopwords"]))
    words = [d["word"] for d in items]
    counts = [d["count"] for d in items]
    bar_colors = [
        SENTIMENT_COLORS["negative"] if d["kept_in_model_cleaner"] else ACCENT_BLUE
        for d in items
    ]
    bars = ax_bar.barh(words, counts, color=bar_colors, edgecolor="white", linewidth=0.6)
    ax_bar.set_xlim(0, max(counts) * 1.17)
    _add_bar_labels(ax_bar, bars)
    ax_bar.set_xlabel("Occurrences in Raw Tweets")
    ax_bar.set_title("Top 20 Standard English Stopwords in Raw Tweets")

    # Manual legend distinguishing preserved negations
    from matplotlib.patches import Patch

    legend_handles = [
        Patch(facecolor=ACCENT_BLUE, label="Removed by model cleaner"),
        Patch(facecolor=SENTIMENT_COLORS["negative"], label="Negation (kept in model cleaner)"),
    ]
    ax_bar.legend(
        handles=legend_handles,
        loc="lower right",
        frameon=True,
        facecolor="white",
        edgecolor="#CFD6DF",
        fontsize=8.8,
    )

    # Right panel: Token composition pie/donut
    comp = plot_data["token_composition"]
    comp_labels = list(comp.keys())
    comp_vals = list(comp.values())
    total_toks = sum(comp_vals)
    comp_colors = [ACCENT_BLUE, SENTIMENT_COLORS["negative"], SENTIMENT_COLORS["positive"]]
    wedges, texts, autotexts = ax_comp.pie(
        comp_vals,
        labels=None,
        colors=comp_colors,
        startangle=140,
        autopct=lambda pct: f"{pct:.1f}%" if pct >= 5.0 else "",
        pctdistance=0.77,
        wedgeprops={"width": 0.42, "edgecolor": "white", "linewidth": 1.6},
    )
    for at in autotexts:
        at.set_color("white")
        at.set_fontweight("bold")
        at.set_fontsize(9.5)
    ax_comp.text(
        0,
        0,
        f"{total_toks:,}\nraw tokens",
        ha="center",
        va="center",
        fontsize=11,
        fontweight="bold",
        color="#222A33",
    )
    legend_labels = [
        f"{lbl.replace(chr(10), ' ')}: {val:,} ({100.0 * val / total_toks:.1f}%)"
        for lbl, val in zip(comp_labels, comp_vals)
    ]
    ax_comp.legend(
        wedges,
        legend_labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.02),
        frameon=False,
        fontsize=9.2,
    )
    ax_comp.set_title("Raw Token Composition")

    fig.suptitle(
        "Module 1 EDA — Stopword Identification & Negation Preservation",
        fontsize=14.5,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=[0, 0.06, 1, 0.935], w_pad=2.0)
    fig.savefig(out_path, dpi=DPI)
    plt.close(fig)


def plot_length_distributions(df: pd.DataFrame, out_path: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(14.0, 9.2))
    ax_char_h, ax_char_b, ax_word_h, ax_word_b = axes.flat

    # Top-left: Character length histogram
    char_vals = df["char_len"].to_numpy()
    char_med = float(np.median(char_vals))
    char_p95 = float(np.percentile(char_vals, 95))
    ax_char_h.hist(char_vals, bins=32, color=ACCENT_BLUE, alpha=0.85, edgecolor="white", linewidth=0.5)
    ax_char_h.axvline(char_med, color=ACCENT_GOLD, linestyle="--", linewidth=2.0, label=f"Median: {char_med:.0f}")
    ax_char_h.axvline(char_p95, color=SENTIMENT_COLORS["negative"], linestyle=":", linewidth=2.0, label=f"P95: {char_p95:.0f}")
    ax_char_h.set_xlabel("Characters per Raw Tweet")
    ax_char_h.set_ylabel("Number of Tweets")
    ax_char_h.set_title("Raw Character Length Distribution")
    ax_char_h.legend(frameon=True, facecolor="white", edgecolor="#CFD6DF", fontsize=8.8)

    # Top-right: Character length boxplot by sentiment
    char_groups = [df.loc[df["label"] == lbl, "char_len"].to_numpy() for lbl in LABEL_ORDER]
    bp_char = ax_char_b.boxplot(
        char_groups,
        tick_labels=[lbl.title() for lbl in LABEL_ORDER],
        patch_artist=True,
        showfliers=False,
        medianprops={"color": "#1A1F26", "linewidth": 1.8},
        whiskerprops={"color": "#4A5563"},
        capprops={"color": "#4A5563"},
    )
    for patch, lbl in zip(bp_char["boxes"], LABEL_ORDER):
        patch.set_facecolor(SENTIMENT_COLORS[lbl])
        patch.set_alpha(0.82)
        patch.set_edgecolor("#2B3440")
    ax_char_b.set_ylabel("Characters per Raw Tweet")
    ax_char_b.set_title("Character Length by Sentiment (Outliers Hidden)")

    # Bottom-left: Raw word count histogram
    word_vals = df["word_count"].to_numpy()
    word_med = float(np.median(word_vals))
    word_p95 = float(np.percentile(word_vals, 95))
    max_w = int(word_vals.max())
    bins_w = np.arange(0, max_w + 2) - 0.5
    ax_word_h.hist(word_vals, bins=bins_w, color=SENTIMENT_COLORS["positive"], alpha=0.85, edgecolor="white", linewidth=0.5)
    ax_word_h.axvline(word_med, color=ACCENT_GOLD, linestyle="--", linewidth=2.0, label=f"Median: {word_med:.0f}")
    ax_word_h.axvline(word_p95, color=SENTIMENT_COLORS["negative"], linestyle=":", linewidth=2.0, label=f"P95: {word_p95:.0f}")
    ax_word_h.set_xlabel("Words per Raw Tweet (Whitespace Split)")
    ax_word_h.set_ylabel("Number of Tweets")
    ax_word_h.set_title("Raw Word Count Distribution")
    ax_word_h.legend(frameon=True, facecolor="white", edgecolor="#CFD6DF", fontsize=8.8)

    # Bottom-right: Raw word count boxplot by sentiment + mean cleaned tokens annotation
    word_groups = [df.loc[df["label"] == lbl, "word_count"].to_numpy() for lbl in LABEL_ORDER]
    bp_word = ax_word_b.boxplot(
        word_groups,
        tick_labels=[lbl.title() for lbl in LABEL_ORDER],
        patch_artist=True,
        showfliers=False,
        medianprops={"color": "#1A1F26", "linewidth": 1.8},
        whiskerprops={"color": "#4A5563"},
        capprops={"color": "#4A5563"},
    )
    for idx, (patch, lbl) in enumerate(zip(bp_word["boxes"], LABEL_ORDER), start=1):
        patch.set_facecolor(SENTIMENT_COLORS[lbl])
        patch.set_alpha(0.82)
        patch.set_edgecolor("#2B3440")
        clean_mean = df.loc[df["label"] == lbl, "cleaned_token_count"].mean()
        ax_word_b.text(
            idx,
            -3.0,
            f"cleaned avg:\n{clean_mean:.1f} toks",
            ha="center",
            va="center",
            fontsize=8.0,
            color="#2B3440",
            bbox={"boxstyle": "round,pad=0.24", "facecolor": "white", "edgecolor": "#CFD6DF", "alpha": 0.95},
        )
    max_group_w = max(float(np.max(g)) for g in word_groups)
    ax_word_b.axhline(0, color="#CFD6DF", linewidth=0.8, linestyle="--")
    ax_word_b.set_ylim(-5.8, max_group_w + 3.0)
    tick_step = 5 if max_group_w <= 60 else 10
    ax_word_b.set_yticks(list(range(0, int(max_group_w) + 1, tick_step)))
    ax_word_b.set_ylabel("Words per Raw Tweet")
    ax_word_b.set_title("Word Count by Sentiment (Outliers Hidden)")

    fig.suptitle(
        "Module 1 EDA — Tweet Length Distributions (Characters & Words)",
        fontsize=14.5,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=[0, 0.01, 1, 0.945], h_pad=2.4, w_pad=2.0)
    fig.savefig(out_path, dpi=DPI)
    plt.close(fig)


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    configure_style()
    ensure_dirs()

    df_raw, df, source_meta = load_raw_dataset()
    dataset_summary, parsed_ts = build_dataset_summary(df_raw, df, source_meta)
    eda_summary, plot_data = build_eda_summary(df)

    # Save JSON summaries
    ds_path = OUTPUTS_DIR / "m1_dataset_summary.json"
    eda_path = OUTPUTS_DIR / "m1_eda_summary.json"
    ds_path.write_text(json.dumps(dataset_summary, indent=2, ensure_ascii=False), encoding="utf-8")
    eda_path.write_text(json.dumps(eda_summary, indent=2, ensure_ascii=False), encoding="utf-8")

    # Save 4 publication-quality charts
    class_png = OUTPUTS_DIR / "m1_class_dist.png"
    word_png = OUTPUTS_DIR / "m1_word_freq.png"
    stop_png = OUTPUTS_DIR / "m1_stopwords.png"
    len_png = OUTPUTS_DIR / "m1_length_dist.png"

    plot_class_distribution(plot_data["df"], parsed_ts, source_meta, class_png)
    plot_word_frequencies(plot_data, word_png)
    plot_stopwords(plot_data, stop_png)
    plot_length_distributions(plot_data["df"], len_png)

    print(f"[module1] Analyzed {dataset_summary['total_records_raw']:,} raw records ({dataset_summary['dataset_name']})")
    print(
        "[module1] Class distribution: "
        + ", ".join(
            f"{lbl}={dataset_summary['class_distribution'][lbl]['count']:,} "
            f"({dataset_summary['class_distribution'][lbl]['pct']}%)"
            for lbl in LABEL_ORDER
        )
    )
    sw = eda_summary["stopword_analysis"]
    print(
        f"[module1] Stopwords: {sw['total_standard_stopwords']:,}/{sw['total_raw_tokens']:,} "
        f"({sw['stopword_pct_of_raw_tokens']}%); negations preserved: {sw['preserved_negation_tokens_total']:,}"
    )
    wf = eda_summary["word_frequency"]
    print(
        f"[module1] Cleaned vocab: {wf['unique_cleaned_vocab_size']:,} unique tokens; "
        f"empty after cleaning: {wf['empty_after_cleaning_count']}"
    )
    for p in (ds_path, eda_path, class_png, word_png, stop_png, len_png):
        print(f"[module1] Wrote {p.relative_to(PROJECT_ROOT).as_posix()} ({p.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
