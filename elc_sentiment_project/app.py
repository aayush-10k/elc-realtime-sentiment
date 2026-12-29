"""Phase 6 — Module 5: Streamlit Real-Time Social Media Sentiment Dashboard.

Run locally with:
  streamlit run app.py
"""

from __future__ import annotations

import json
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    DEFAULT_NEG_ALERT_THRESHOLD,
    DEFAULT_WINDOW_SIZE,
    EMERGENCY_KEYWORDS,
    LABEL_ORDER,
    MODEL_META_PATH,
    MODEL_PATH,
    OUTPUTS_DIR,
    TEST_PATH,
)
from src.preprocessing import NEGATION_WORDS, preprocess_steps

SENTIMENT_COLORS = {
    "negative": "#D55E00",
    "neutral": "#0072B2",
    "positive": "#009E73",
}

EMERGENCY_RE = re.compile(
    r"\b(" + "|".join(re.escape(kw) for kw in EMERGENCY_KEYWORDS) + r")\b",
    flags=re.IGNORECASE,
)

PRESETS: Dict[str, str] = {
    "Positive": "@SouthwestAir Thank you so much for the smooth boarding and amazing friendly crew!",
    "Negative": "@USAirways Worst delay ever, waited 5 hours with no updates and lost my bag.",
    "Neutral": "@united What time does flight 412 board at gate B12 tomorrow morning?",
    "Sarcastic": "Oh fantastic, another 6-hour delay with zero updates. Best travel day ever!",
    "Emoji-Only": "😡👎💀",
    "Emergency": "We are stranded on the tarmac with a medical emergency and no one is helping!",
}


def find_emergency_keywords(text: str) -> List[str]:
    """Match configured urgent keywords on word boundaries (deduplicated, lowercased)."""
    if not text:
        return []
    seen = set()
    hits: List[str] = []
    for match in EMERGENCY_RE.finditer(text):
        kw = match.group(1).lower()
        if kw not in seen:
            seen.add(kw)
            hits.append(kw)
    return hits


def predict_single(pipe: Any, raw_text: str) -> Dict[str, Any]:
    """Run cleaning + TF-IDF/LogReg inference with per-stage timing."""
    t0 = time.perf_counter()
    steps = preprocess_steps(raw_text)
    cleaned = str(steps["cleaned_text"])
    t1 = time.perf_counter()
    probs_arr = pipe.predict_proba([cleaned])[0]
    t2 = time.perf_counter()

    classes = [str(c) for c in pipe.classes_]
    probs = {cls: float(probs_arr[i]) for i, cls in enumerate(classes)}
    pred_idx = int(np.argmax(probs_arr))
    pred_label = classes[pred_idx]
    confidence = float(probs_arr[pred_idx])
    keywords = find_emergency_keywords(raw_text)
    is_emergency = bool(keywords) and pred_label == "negative"

    clean_ms = (t1 - t0) * 1000.0
    model_ms = (t2 - t1) * 1000.0
    return {
        "raw_text": raw_text,
        "steps": steps,
        "cleaned_text": cleaned,
        "is_empty_cleaned": cleaned == "",
        "predicted_label": pred_label,
        "probs": probs,
        "confidence": confidence,
        "clean_ms": clean_ms,
        "model_ms": model_ms,
        "total_ms": clean_ms + model_ms,
        "matched_keywords": keywords,
        "is_emergency": is_emergency,
    }


def compute_window_metrics(
    history: List[Dict[str, Any]], window_size: int, neg_threshold_pct: float
) -> Dict[str, Any]:
    """Compute sliding-window sentiment rates, latency stats, and alert flags."""
    if not history:
        return {
            "total": 0,
            "window_count": 0,
            "window_neg_pct": 0.0,
            "window_neu_pct": 0.0,
            "window_pos_pct": 0.0,
            "spike_alert": False,
            "emergency_hits": [],
            "avg_latency_ms": 0.0,
            "p95_latency_ms": 0.0,
            "throughput_pps": 0.0,
            "class_counts": {lbl: 0 for lbl in LABEL_ORDER},
        }

    window = history[-window_size:]
    w_n = len(window)
    w_neg = sum(1 for r in window if r["predicted"] == "negative")
    w_neu = sum(1 for r in window if r["predicted"] == "neutral")
    w_pos = sum(1 for r in window if r["predicted"] == "positive")
    w_neg_pct = 100.0 * w_neg / w_n
    w_neu_pct = 100.0 * w_neu / w_n
    w_pos_pct = 100.0 * w_pos / w_n

    min_for_spike = min(5, window_size)
    spike_alert = (w_n >= min_for_spike) and (w_neg_pct >= neg_threshold_pct)
    emergency_hits = [r for r in window if r["is_emergency"]]

    latencies = np.array([r["latency_ms"] for r in history], dtype=np.float64)
    avg_lat = float(np.mean(latencies))
    p95_lat = float(np.percentile(latencies, 95))
    throughput_pps = (1000.0 / avg_lat) if avg_lat > 0 else 0.0

    counts = {lbl: sum(1 for r in history if r["predicted"] == lbl) for lbl in LABEL_ORDER}
    return {
        "total": len(history),
        "window_count": w_n,
        "window_neg_pct": w_neg_pct,
        "window_neu_pct": w_neu_pct,
        "window_pos_pct": w_pos_pct,
        "spike_alert": spike_alert,
        "emergency_hits": emergency_hits,
        "avg_latency_ms": avg_lat,
        "p95_latency_ms": p95_lat,
        "throughput_pps": throughput_pps,
        "class_counts": counts,
    }


@st.cache_resource
def load_model() -> Any:
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_json_optional(path_str: str) -> Dict[str, Any]:
    path = Path(path_str)
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


@st.cache_data
def load_stream_data() -> pd.DataFrame:
    df = pd.read_csv(TEST_PATH, encoding="utf-8", dtype={"record_id": str})
    df["text"] = df["text"].astype(object).fillna("").astype(str)
    df["airline"] = df["airline"].astype(object).fillna("unknown").astype(str)
    df["label"] = df["label"].astype(object).fillna("").astype(str)
    df["event_time"] = df["event_time"].astype(object).fillna("").astype(str)
    df["event_dt"] = pd.to_datetime(df["event_time"], utc=True, errors="coerce")
    df = df.sort_values(by=["event_dt", "record_id"], ascending=[True, True], na_position="last")
    return df.reset_index(drop=True)


def _escape_md(text: str) -> str:
    """Escape Markdown/LaTeX metacharacters when interpolating untrusted/raw text."""
    collapsed = re.sub(r"[\r\n]+", " ", text)
    return re.sub(r"([\\`*_{}\[\]()#+\-!|$~><])", r"\\\1", collapsed)


def compute_rolling_series(
    history: List[Dict[str, Any]], window_size: int, max_points: int = 150
) -> pd.DataFrame:
    """Compute rolling sentiment shares dynamically for the active window_size."""
    if not history:
        return pd.DataFrame(columns=["seq", *LABEL_ORDER])
    start_idx = max(0, len(history) - max_points)
    rows: List[Dict[str, Any]] = []
    for i in range(start_idx, len(history)):
        win_start = max(0, i + 1 - window_size)
        win = history[win_start : i + 1]
        wn = len(win)
        rows.append(
            {
                "seq": history[i]["seq"],
                "negative": round(100.0 * sum(1 for r in win if r["predicted"] == "negative") / wn, 2),
                "neutral": round(100.0 * sum(1 for r in win if r["predicted"] == "neutral") / wn, 2),
                "positive": round(100.0 * sum(1 for r in win if r["predicted"] == "positive") / wn, 2),
            }
        )
    return pd.DataFrame(rows)


def _init_session_state() -> None:
    defaults: Dict[str, Any] = {
        "live_input": PRESETS["Positive"],
        "live_history": [],
        "stream_cursor": 0,
        "stream_running": False,
        "stream_history": [],
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def _apply_preset(text: str) -> None:
    st.session_state["live_input"] = text


def _process_stream_tick(
    pipe: Any,
    stream_df: pd.DataFrame,
    count: int,
) -> None:
    cursor = int(st.session_state["stream_cursor"])
    total = len(stream_df)
    end = min(cursor + count, total)
    if cursor >= total:
        st.session_state["stream_running"] = False
        return

    history: List[Dict[str, Any]] = st.session_state["stream_history"]

    for idx in range(cursor, end):
        row = stream_df.iloc[idx]
        raw_text = str(row["text"])
        proc_ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
        res = predict_single(pipe, raw_text)
        evt_dt = row["event_dt"]
        evt_str = evt_dt.strftime("%Y-%m-%d %H:%M:%S UTC") if pd.notna(evt_dt) else str(row["event_time"])

        flags: List[str] = []
        if res["is_emergency"]:
            flags.append(f"URGENT ({', '.join(res['matched_keywords'])})")
        elif res["matched_keywords"]:
            flags.append(f"kw: {', '.join(res['matched_keywords'])}")
        if res["is_empty_cleaned"]:
            flags.append("empty-clean")

        rec = {
            "seq": idx + 1,
            "event_time": evt_str,
            "processing_time": proc_ts,
            "airline": str(row["airline"]),
            "text": raw_text,
            "actual": str(row["label"]),
            "predicted": res["predicted_label"],
            "confidence": round(res["confidence"] * 100.0, 1),
            "latency_ms": round(res["total_ms"], 3),
            "is_emergency": res["is_emergency"],
            "matched_keywords": res["matched_keywords"],
            "alert_flag": " | ".join(flags) if flags else "—",
        }
        history.append(rec)

    st.session_state["stream_cursor"] = end
    if end >= total:
        st.session_state["stream_running"] = False


def _inject_styles() -> None:
    st.markdown(
        """
        <style>
        .block-container { padding-top: 1.5rem; padding-bottom: 2rem; }
        .badge-pill {
            display: inline-block;
            padding: 0.35rem 1rem;
            border-radius: 999px;
            color: #FFFFFF;
            font-weight: 700;
            font-size: 1.05rem;
            letter-spacing: 0.03em;
        }
        .kpi-note { font-size: 0.85rem; opacity: 0.8; margin-top: -0.4rem; }
        [data-testid="stMetricValue"] { font-size: 1.55rem; }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _render_sidebar(
    model_meta: Dict[str, Any],
    m4_metrics: Dict[str, Any],
) -> tuple[int, float, float, int]:
    st.sidebar.title("Real-Time Monitor")
    st.sidebar.caption("ELC Module 5 — Social Media Sentiment Pipeline")

    test_m = m4_metrics.get("test_metrics", {})
    acc = test_m.get("accuracy", model_meta.get("val_accuracy"))
    macro_f1 = test_m.get("macro_f1", model_meta.get("val_macro_f1"))
    split_lbl = "Unseen Test" if test_m else "Validation"

    with st.sidebar.container(border=True):
        st.markdown("**Active Model Summary**")
        st.write(f"Pipeline: `{model_meta.get('model_family', 'TF-IDF + LogReg')}`")
        if acc is not None and macro_f1 is not None:
            st.write(f"{split_lbl} Accuracy: **{acc * 100:.2f}%**")
            st.write(f"{split_lbl} Macro-F1: **{macro_f1 * 100:.2f}%**")
        fc = model_meta.get("feature_count")
        fc_txt = f"**{fc:,}**" if isinstance(fc, int) and not isinstance(fc, bool) else "**—**"
        st.write(f"Features: {fc_txt} TF-IDF n-grams")
        st.write(f"Runtime: `sklearn {model_meta.get('sklearn_version', '—')}`")

    st.sidebar.divider()
    st.sidebar.subheader("Stream & Alert Controls")
    window_size = st.sidebar.slider(
        "Sliding Window Size (posts)",
        min_value=10,
        max_value=50,
        value=DEFAULT_WINDOW_SIZE,
        step=1,
    )
    neg_threshold_pct = float(
        st.sidebar.slider(
            "Negative Spike Threshold (%)",
            min_value=40,
            max_value=95,
            value=int(DEFAULT_NEG_ALERT_THRESHOLD * 100),
            step=5,
        )
    )
    tick_delay_s = st.sidebar.slider(
        "Stream Pace (sec / tick)",
        min_value=0.05,
        max_value=1.00,
        value=0.25,
        step=0.05,
    )
    tweets_per_tick = st.sidebar.slider(
        "Tweets per Tick",
        min_value=1,
        max_value=10,
        value=2,
        step=1,
    )

    with st.sidebar.expander(f"Emergency Keywords ({len(EMERGENCY_KEYWORDS)})"):
        st.caption(
            "Matched on word boundaries and escalated as Urgent Alert when predicted "
            "sentiment is `negative`."
        )
        st.write(", ".join(f"`{kw}`" for kw in EMERGENCY_KEYWORDS))

    return window_size, neg_threshold_pct, tick_delay_s, tweets_per_tick


def _render_live_tab(pipe: Any) -> None:
    st.subheader("Live Single-Text Sentiment Analyzer")
    st.caption(
        "Type or paste any post below (or pick a quick preset) to inspect predicted sentiment, "
        "calibrated probabilities, text cleaning steps, emergency keyword flags, and inference latency."
    )

    btn_cols = st.columns(len(PRESETS))
    for col, (label, sample_txt) in zip(btn_cols, PRESETS.items()):
        col.button(
            label,
            key=f"preset_{label}",
            on_click=_apply_preset,
            args=(sample_txt,),
            width="stretch",
        )

    raw_text = st.text_area(
        "Social media post / tweet",
        key="live_input",
        height=100,
        placeholder="Enter a tweet or message to classify in real time...",
    )
    analyze_col, clear_col, _ = st.columns([1.3, 1.3, 5.4])
    analyze_clicked = analyze_col.button("Analyze Sentiment", type="primary", width="stretch")
    if clear_col.button("Clear History", width="stretch"):
        st.session_state["live_history"] = []

    if not raw_text or not raw_text.strip():
        st.info("Enter text above or click a preset button to run live sentiment analysis.")
        return

    res = predict_single(pipe, raw_text)
    if analyze_clicked:
        st.session_state["live_history"].append(
            {
                "time_utc": datetime.now(timezone.utc).strftime("%H:%M:%S"),
                "text": raw_text[:120],
                "predicted": res["predicted_label"],
                "confidence_%": round(res["confidence"] * 100.0, 1),
                "latency_ms": round(res["total_ms"], 3),
                "keywords": ", ".join(res["matched_keywords"]) if res["matched_keywords"] else "—",
            }
        )

    pred = res["predicted_label"]
    color = SENTIMENT_COLORS[pred]
    left_col, right_col = st.columns([1.05, 1.25], gap="large")

    with left_col:
        with st.container(border=True):
            st.markdown(
                f'<span class="badge-pill" style="background:{color};">{pred.upper()}</span>',
                unsafe_allow_html=True,
            )
            m1, m2 = st.columns(2)
            m1.metric("Confidence", f"{res['confidence'] * 100:.1f}%")
            m2.metric("Total Latency", f"{res['total_ms']:.3f} ms")
            st.caption(f"Breakdown — Clean: `{res['clean_ms']:.2f} ms` · Model: `{res['model_ms']:.2f} ms`")

            if res["is_emergency"]:
                st.error(
                    f"🚨 **Emergency Flag:** Negative sentiment matched urgent keyword(s): "
                    f"{', '.join(f'`{k}`' for k in res['matched_keywords'])}"
                )
            elif res["matched_keywords"]:
                st.warning(
                    f"⚠️ Urgent keyword(s) detected ({', '.join(f'`{k}`' for k in res['matched_keywords'])}), "
                    f"but sentiment is **{pred}** (not escalated)."
                )
            if res["is_empty_cleaned"]:
                st.warning(
                    "No alphabetic tokens remained after cleaning (e.g., emoji-only or URL-only input), "
                    "so TF-IDF produced an all-zero vector and the prediction falls back to the model's "
                    "fitted intercept baseline (neutral-leaning rather than overall training class priors)."
                )

    with right_col:
        prob_df = pd.DataFrame(
            {
                "Sentiment": [lbl.title() for lbl in LABEL_ORDER],
                "Probability": [round(res["probs"][lbl] * 100.0, 2) for lbl in LABEL_ORDER],
                "Color": [SENTIMENT_COLORS[lbl] for lbl in LABEL_ORDER],
            }
        )
        bars = (
            alt.Chart(prob_df)
            .mark_bar(cornerRadiusEnd=4, size=24)
            .encode(
                y=alt.Y(
                    "Sentiment:N",
                    sort=[lbl.title() for lbl in LABEL_ORDER],
                    title=None,
                    axis=alt.Axis(labelOverlap=False),
                ),
                x=alt.X("Probability:Q", scale=alt.Scale(domain=[0, 100]), title="Probability (%)"),
                color=alt.Color(
                    "Sentiment:N",
                    scale=alt.Scale(
                        domain=[lbl.title() for lbl in LABEL_ORDER],
                        range=[SENTIMENT_COLORS[lbl] for lbl in LABEL_ORDER],
                    ),
                    legend=None,
                ),
                tooltip=["Sentiment:N", alt.Tooltip("Probability:Q", format=".2f")],
            )
        )
        labels = bars.mark_text(align="left", baseline="middle", dx=5, fontWeight="bold").encode(
            text=alt.Text("Probability:Q", format=".1f")
        )
        chart = (bars + labels).properties(height=210, title="Class Probability Distribution (%)")
        st.altair_chart(chart, width="stretch")

    with st.expander("Inspect Text Preprocessing Steps"):
        steps = res["steps"]
        kept_negs = [t for t in steps["lemmatized"] if t in NEGATION_WORDS]
        st.markdown("**1. Raw:**")
        st.code(steps["raw"], language=None)
        st.markdown("**2. Noise removed & lowercased:**")
        st.code(steps["noise_removed_lowercased"] or "(empty)", language=None)
        st.markdown(f"**3. Removed stopwords:** `{steps['removed_stopwords']}`")
        st.markdown(f"**4. Preserved negations:** `{kept_negs}`")
        st.markdown(f"**5. Final cleaned text fed to TF-IDF:** `{res['cleaned_text'] or '(empty)'}`")

    if st.session_state["live_history"]:
        st.markdown("**Session Analysis History (Latest First)**")
        hist_df = pd.DataFrame(reversed(st.session_state["live_history"][-10:]))
        st.dataframe(hist_df, width="stretch", hide_index=True)


def _render_stream_tab(
    pipe: Any,
    stream_df: pd.DataFrame,
    window_size: int,
    neg_threshold_pct: float,
    tick_delay_s: float,
    tweets_per_tick: int,
) -> None:
    st.subheader("Simulated Real-Time Tweet Stream Dashboard")
    st.caption(
        "Replays the unseen held-out test split sorted chronologically by `event_time` "
        "(mapped from raw `tweet_created`; **event-time**) while recording live inference timestamps (**processing-time**)."
    )

    total_stream = len(stream_df)
    c1, c2, c3, c4, c5 = st.columns([1.0, 1.0, 1.2, 1.0, 2.5])
    if c1.button("Start", type="primary", width="stretch", disabled=st.session_state["stream_cursor"] >= total_stream):
        st.session_state["stream_running"] = True
    if c2.button("Pause", width="stretch", disabled=not st.session_state["stream_running"]):
        st.session_state["stream_running"] = False
    step_clicked = c3.button(
        f"Step (+{tweets_per_tick})",
        width="stretch",
        disabled=st.session_state["stream_cursor"] >= total_stream,
    )
    if c4.button("Reset", width="stretch"):
        st.session_state["stream_running"] = False
        st.session_state["stream_cursor"] = 0
        st.session_state["stream_history"] = []

    if step_clicked:
        _process_stream_tick(pipe, stream_df, tweets_per_tick)
    elif st.session_state["stream_running"] and st.session_state["stream_cursor"] < total_stream:
        _process_stream_tick(pipe, stream_df, tweets_per_tick)

    cursor = int(st.session_state["stream_cursor"])
    status_txt = (
        "RUNNING" if st.session_state["stream_running"]
        else ("COMPLETE" if cursor >= total_stream else "PAUSED")
    )
    c5.progress(cursor / max(1, total_stream), text=f"Stream {status_txt}: {cursor:,} / {total_stream:,} unseen tweets")

    history: List[Dict[str, Any]] = st.session_state["stream_history"]
    metrics = compute_window_metrics(history, window_size, neg_threshold_pct)

    # KPI strip
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Total Processed", f"{metrics['total']:,}", f"{100.0 * metrics['total'] / max(1, total_stream):.1f}% of stream")
    k2.metric("Model Throughput", f"{metrics['throughput_pps']:,.0f} posts/s", "steady-state inference")
    k3.metric("Avg / P95 Latency", f"{metrics['avg_latency_ms']:.2f} ms", f"p95: {metrics['p95_latency_ms']:.2f} ms")
    k4.metric(
        f"Window Neg % (last {metrics['window_count']})",
        f"{metrics['window_neg_pct']:.1f}%",
        f"threshold: {neg_threshold_pct:.0f}%",
        delta_color="inverse",
    )

    # Anomaly & Emergency Alert Banner
    if metrics["total"] > 0:
        if metrics["spike_alert"]:
            st.error(
                f"🚨 **NEGATIVE SENTIMENT SPIKE ALERT:** {metrics['window_neg_pct']:.1f}% negative "
                f"in the last {metrics['window_count']} posts (threshold ≥ {neg_threshold_pct:.0f}%)."
            )
        if metrics["emergency_hits"]:
            latest_em = metrics["emergency_hits"][-1]
            safe_snippet = _escape_md(latest_em["text"][:140])
            st.error(
                f"⚠️ **URGENT KEYWORD FLAG ({len(metrics['emergency_hits'])} in window):** "
                f"Keywords `{', '.join(latest_em['matched_keywords'])}` in negative post #{latest_em['seq']}: "
                f"\"{safe_snippet}\""
            )
        if not metrics["spike_alert"] and not metrics["emergency_hits"]:
            st.success(
                f"✅ Stream nominal — negative rate ({metrics['window_neg_pct']:.1f}%) below "
                f"{neg_threshold_pct:.0f}% threshold; no urgent negative alerts in current window."
            )
    else:
        st.info("Click **Start** or **Step** above to begin replaying the unseen test stream.")
        return

    # Chart 1: Rolling Sentiment Share over Sliding Window (computed live for active window_size)
    roll_df = compute_rolling_series(history, window_size, max_points=150)
    roll_long = roll_df.melt(id_vars=["seq"], value_vars=LABEL_ORDER, var_name="Sentiment", value_name="Share")
    roll_long["Sentiment"] = roll_long["Sentiment"].str.title()

    roll_chart = (
        alt.Chart(roll_long)
        .mark_line(strokeWidth=2.3, point=True)
        .encode(
            x=alt.X("seq:Q", title="Processed Event Index"),
            y=alt.Y("Share:Q", scale=alt.Scale(domain=[0, 100]), title="Rolling Share (%)"),
            color=alt.Color(
                "Sentiment:N",
                scale=alt.Scale(
                    domain=[lbl.title() for lbl in LABEL_ORDER],
                    range=[SENTIMENT_COLORS[lbl] for lbl in LABEL_ORDER],
                ),
            ),
            tooltip=["seq:Q", "Sentiment:N", alt.Tooltip("Share:Q", format=".1f")],
        )
    )
    thresh_line = (
        alt.Chart(pd.DataFrame({"y": [neg_threshold_pct]}))
        .mark_rule(color="#D55E00", strokeDash=[6, 4], strokeWidth=1.5)
        .encode(y="y:Q")
    )
    st.altair_chart(
        (roll_chart + thresh_line).properties(height=270, title=f"Rolling Sentiment Share (Window = {window_size} posts, dashed = Neg Alert Threshold)"),
        width="stretch",
    )

    ch_left, ch_right = st.columns(2, gap="medium")
    with ch_left:
        cnt_df = pd.DataFrame(
            {
                "Sentiment": [lbl.title() for lbl in LABEL_ORDER],
                "Count": [metrics["class_counts"][lbl] for lbl in LABEL_ORDER],
            }
        )
        cnt_chart = (
            alt.Chart(cnt_df)
            .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
            .encode(
                x=alt.X("Sentiment:N", sort=[lbl.title() for lbl in LABEL_ORDER], title=None),
                y=alt.Y("Count:Q", title="Cumulative Tweets"),
                color=alt.Color(
                    "Sentiment:N",
                    scale=alt.Scale(
                        domain=[lbl.title() for lbl in LABEL_ORDER],
                        range=[SENTIMENT_COLORS[lbl] for lbl in LABEL_ORDER],
                    ),
                    legend=None,
                ),
                tooltip=["Sentiment:N", "Count:Q"],
            )
            .properties(height=230, title="Cumulative Sentiment Counts")
        )
        st.altair_chart(cnt_chart, width="stretch")

    with ch_right:
        lat_df = pd.DataFrame(
            [{"seq": r["seq"], "latency_ms": r["latency_ms"]} for r in history[-100:]]
        )
        lat_chart = (
            alt.Chart(lat_df)
            .mark_line(point=True, color="#0072B2", strokeWidth=1.8)
            .encode(
                x=alt.X("seq:Q", title="Processed Event Index"),
                y=alt.Y("latency_ms:Q", title="Inference Latency (ms)"),
                tooltip=["seq:Q", alt.Tooltip("latency_ms:Q", format=".3f")],
            )
            .properties(height=230, title="Per-Post Inference Latency Trace (last 100)")
        )
        st.altair_chart(lat_chart, width="stretch")

    # Live feed table (last 15 newest first)
    st.markdown("**Live Feed (Latest 15 Posts — Event-Time vs. Processing-Time)**")
    feed_cols = [
        "seq",
        "event_time",
        "processing_time",
        "airline",
        "predicted",
        "confidence",
        "latency_ms",
        "alert_flag",
        "text",
    ]
    feed_df = pd.DataFrame(reversed(history[-15:]))[feed_cols].rename(
        columns={
            "seq": "#",
            "confidence": "conf_%",
            "latency_ms": "lat_ms",
        }
    )
    st.dataframe(feed_df, width="stretch", hide_index=True)

    if st.session_state["stream_running"] and st.session_state["stream_cursor"] < total_stream:
        time.sleep(tick_delay_s)
        st.rerun()


def _render_insights_tab() -> None:
    st.subheader("Model Insights, Benchmark & Module Reports")
    bench = load_json_optional(str(OUTPUTS_DIR / "m5_latency_benchmark.json"))
    m4 = load_json_optional(str(OUTPUTS_DIR / "m4_metrics.json"))

    if bench:
        sr = bench.get("single_record_benchmark", {})
        tot = sr.get("total_ms", {})
        b1, b2, b3, b4 = st.columns(4)
        b1.metric("Cold-Start Load", f"{bench.get('cold_start_load_ms', 0):.1f} ms")
        b2.metric("Single Mean Latency", f"{tot.get('mean', 0):.3f} ms", f"p95: {tot.get('p95', 0):.3f} ms")
        b3.metric("Single Throughput", f"{sr.get('throughput_posts_per_sec', 0):,.0f} posts/s")
        mb = bench.get("micro_batch_benchmark", [])
        if mb:
            b4.metric(f"Batch-{mb[-1]['batch_size']} Throughput", f"{mb[-1]['throughput_posts_per_sec']:,.0f} posts/s")

        if mb:
            mb_df = pd.DataFrame(mb)
            mb_disp = mb_df.rename(
                columns={
                    "batch_size": "Batch",
                    "repeats": "Reps",
                    "mean_batch_ms": "Mean (ms)",
                    "p95_batch_ms": "P95 (ms)",
                    "mean_per_record_ms": "ms/Post",
                    "throughput_posts_per_sec": "Posts/s",
                }
            )
            col_t, col_c = st.columns([1.25, 1.0], gap="medium")
            with col_t:
                st.markdown("**Micro-Batch Scaling Benchmark (`test.csv`)**")
                st.dataframe(mb_disp, width="stretch", hide_index=True)
            with col_c:
                st.markdown("**Throughput vs. Batch Size**")
                tp_chart = (
                    alt.Chart(mb_df)
                    .mark_bar(color="#0072B2", cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
                    .encode(
                        x=alt.X("batch_size:O", title="Batch Size", axis=alt.Axis(labelAngle=0)),
                        y=alt.Y("throughput_posts_per_sec:Q", title="Throughput (posts/sec)"),
                        tooltip=["batch_size:O", "mean_per_record_ms:Q", "throughput_posts_per_sec:Q"],
                    )
                    .properties(height=210)
                )
                st.altair_chart(tp_chart, width="stretch")

        with st.expander("Real-Time Data Flow Pipeline"):
            for step in bench.get("data_flow_pipeline", []):
                st.markdown(f"- {step}")
    else:
        st.info("Run `src/benchmark_inference.py` to populate latency and throughput metrics.")

    if m4:
        diag = m4.get("fit_diagnosis", {})
        st.info(
            f"**Module 4 Fit Diagnosis ({diag.get('status', 'unknown').replace('_', ' ').title()}):** "
            f"{diag.get('interpretation', '')}"
        )

    st.divider()
    gallery = [
        ("m4_confusion_matrix.png", "Module 4 — Confusion Matrix (Unseen Test Set)"),
        ("m4_learning_curve.png", "Module 4 — 5-Fold Stratified Learning Curves"),
        ("m1_class_dist.png", "Module 1 — Class, Airline, Negative Reason & Event-Time Overview"),
        ("m1_word_freq.png", "Module 1 — Word Frequency Extraction"),
        ("m6_perturbation_shifts.png", "Module 6 — Controlled Perturbation Probability Shifts"),
    ]
    available = [(OUTPUTS_DIR / fname, caption) for fname, caption in gallery if (OUTPUTS_DIR / fname).exists()]
    if available:
        for i in range(0, len(available), 2):
            cols = st.columns(2, gap="medium")
            for col, (img_path, caption) in zip(cols, available[i : i + 2]):
                col.image(str(img_path), caption=caption, width="stretch")
    else:
        st.info("No pre-generated report plots found in `outputs/`.")


def main() -> None:
    st.set_page_config(
        page_title="ELC Real-Time Sentiment Analyzer",
        page_icon="📡",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    _inject_styles()
    _init_session_state()

    if not MODEL_PATH.exists():
        st.error(
            f"Model artifact not found at `{MODEL_PATH}`. "
            "Run `python src/module3_train.py` first."
        )
        st.stop()

    pipe = load_model()
    model_meta = load_json_optional(str(MODEL_META_PATH))
    m4_metrics = load_json_optional(str(OUTPUTS_DIR / "m4_metrics.json"))

    window_size, neg_threshold_pct, tick_delay_s, tweets_per_tick = _render_sidebar(model_meta, m4_metrics)

    st.title("📡 Real-Time Social Media Sentiment Analyzer")
    st.markdown(
        '<p class="kpi-note">Ingestion → Pure-Python Text Cleaning → TF-IDF (unigrams+bigrams) '
        "→ Logistic Regression → Sliding-Window Alerting & Live Monitoring</p>",
        unsafe_allow_html=True,
    )

    tab1, tab2, tab3 = st.tabs(
        [
            "Live Text Analyzer",
            "Simulated Real-Time Stream",
            "Model Insights & Reports",
        ]
    )
    with tab1:
        _render_live_tab(pipe)
    with tab2:
        if not TEST_PATH.exists():
            st.error(f"Unseen test split missing at `{TEST_PATH}`. Run `src/download_data.py` first.")
        else:
            stream_df = load_stream_data()
            _render_stream_tab(pipe, stream_df, window_size, neg_threshold_pct, tick_delay_s, tweets_per_tick)
    with tab3:
        _render_insights_tab()


if __name__ == "__main__":
    main()
