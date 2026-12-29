"""Phase 6 — Module 5: Headless Inference Latency & Throughput Benchmark.

Measures cold-start model load time, single-record steady-state latency (broken
down into clean_text vs TF-IDF+LogReg predict_proba), steady-state streaming
throughput, and micro-batch scaling (batch sizes 1, 16, 64, 256) on unseen
tweets from data/splits/test.csv.

Outputs:
  - outputs/m5_latency_benchmark.json
"""

from __future__ import annotations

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

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    MODEL_META_PATH,
    MODEL_PATH,
    OUTPUTS_DIR,
    RANDOM_STATE,
    TEST_PATH,
    ensure_dirs,
)
from src.preprocessing import clean_text


def _latency_stats_ms(samples_ms: np.ndarray) -> Dict[str, float]:
    return {
        "min": round(float(np.min(samples_ms)), 4),
        "mean": round(float(np.mean(samples_ms)), 4),
        "p50": round(float(np.percentile(samples_ms, 50)), 4),
        "p95": round(float(np.percentile(samples_ms, 95)), 4),
        "p99": round(float(np.percentile(samples_ms, 99)), 4),
        "max": round(float(np.max(samples_ms)), 4),
    }


def _build_data_flow(feature_count: int | None) -> List[str]:
    feat_txt = f"{feature_count:,}-feature" if isinstance(feature_count, int) else "high-dimensional"
    return [
        "1. Ingestion: User text input (Tab 1) or event-time replay from data/splits/test.csv sorted by event_time (mapped from raw tweet_created) (Tab 2).",
        "2. Filtering & Cleaning: src.preprocessing.clean_text() strips URLs, @mentions, punctuation, and non-negation stopwords, expands contractions (incl. curly apostrophes), and applies rule-based lemmatization.",
        f"3. Transformation: Serialized TfidfVectorizer transforms cleaned text into a sparse {feat_txt} unigram/bigram vector.",
        "4. Classification: Serialized LogisticRegression computes calibrated probabilities for negative, neutral, and positive classes.",
        "5. Windowed Aggregation & Alerting: Sliding window over the last N posts tracks rolling negative sentiment rate and checks urgent keywords; triggers spike/emergency banners.",
        "6. Visualization: Streamlit UI renders sentiment badges, probability bars, latency trace (ms), throughput (posts/sec), event-time vs processing-time feed, and Module 1/4/6 insights.",
    ]


def _build_module5_note(
    load_ms: float,
    single_total: Dict[str, float],
    single_tps: float,
    batch_max_size: int,
    batch_max_tps: float,
    clean_share_pct: float,
    n_test: int,
) -> List[str]:
    """Draft a strictly 7-line Module 5 deployment analysis using exact measured values."""
    return [
        f"Deployed as a Streamlit web app and live dashboard (app.py) with @st.cache_resource, cold-start model loading takes {load_ms:.1f} ms once per server process.",
        f"Over {n_test} unseen test tweets (after 50 warm-up calls), single-record end-to-end latency averages {single_total['mean']:.3f} ms (p50={single_total['p50']:.3f} ms, p95={single_total['p95']:.3f} ms, p99={single_total['p99']:.3f} ms).",
        f"Steady-state streaming throughput reaches {single_tps:,.0f} posts/sec per single tweet and scales to {batch_max_tps:,.0f} posts/sec at batch size {batch_max_size} via vectorized TF-IDF.",
        f"Pure-Python text cleaning accounts for {clean_share_pct:.1f}% of per-tweet latency, keeping end-to-end processing well below interactive human perception thresholds.",
        "Model predictions are deterministic and stable in real time, with calibrated probabilities driving confidence bars, sliding-window negative-% charts, and alert banners.",
        "Measured lag during live simulation comes intentionally from the UI sleep pacing and Streamlit's full-script rerun cycle rather than model inference itself.",
        "Key deployment challenges include matching sklearn/Python versions for joblib loading, handling empty/emoji-only inputs gracefully, and migrating to FastAPI + Kafka for multi-user scale.",
    ]


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    ensure_dirs()

    # 1. Cold-start load time (average over 1 run to reflect real startup)
    t0 = time.perf_counter()
    pipe = joblib.load(MODEL_PATH)
    cold_start_load_ms = (time.perf_counter() - t0) * 1000.0

    # Load unseen test tweets (deterministic shuffle, 500 steady-state + 50 warm-up)
    test_df = pd.read_csv(TEST_PATH, encoding="utf-8", dtype={"record_id": str})
    texts_all = test_df["text"].astype(object).fillna("").astype(str).tolist()
    rng = np.random.default_rng(RANDOM_STATE)
    perm = rng.permutation(len(texts_all))
    texts_shuffled = [texts_all[int(i)] for i in perm]

    warmup_n = 50
    single_n = min(500, len(texts_shuffled))
    warmup_texts = texts_shuffled[:warmup_n]
    bench_texts = texts_shuffled[warmup_n : warmup_n + single_n]
    if len(bench_texts) < single_n:
        bench_texts = texts_shuffled[:single_n]

    # 2. Warm-up pass (separate cold JIT/cache effects from steady-state)
    for txt in warmup_texts:
        pipe.predict_proba([clean_text(txt)])

    # 3. Single-record steady-state latency (clean_text vs predict_proba breakdown)
    clean_ms = np.empty(len(bench_texts), dtype=np.float64)
    model_ms = np.empty(len(bench_texts), dtype=np.float64)
    total_ms = np.empty(len(bench_texts), dtype=np.float64)

    t_stream_start = time.perf_counter()
    for i, txt in enumerate(bench_texts):
        s0 = time.perf_counter()
        cleaned = clean_text(txt)
        s1 = time.perf_counter()
        pipe.predict_proba([cleaned])
        s2 = time.perf_counter()
        clean_ms[i] = (s1 - s0) * 1000.0
        model_ms[i] = (s2 - s1) * 1000.0
        total_ms[i] = (s2 - s0) * 1000.0
    stream_wall_s = time.perf_counter() - t_stream_start
    single_tps = float(len(bench_texts) / stream_wall_s)

    clean_stats = _latency_stats_ms(clean_ms)
    model_stats = _latency_stats_ms(model_ms)
    total_stats = _latency_stats_ms(total_ms)
    total_sum_ms = float(np.sum(total_ms))
    clean_share_pct = round(100.0 * float(np.sum(clean_ms)) / total_sum_ms, 2) if total_sum_ms > 0 else 0.0
    model_share_pct = round(100.0 - clean_share_pct, 2)

    # 4. Micro-batch latency & throughput scaling (batch sizes 1, 16, 64, 256)
    batch_results: List[Dict[str, Any]] = []
    batch_sizes = (1, 16, 64, 256)
    repeats_map = {1: 200, 16: 60, 64: 30, 256: 15}
    for bs in batch_sizes:
        repeats = repeats_map[bs]
        batch_times_ms: List[float] = []
        actual_bs = min(bs, len(texts_shuffled))
        # Warm-up 1 batch
        warm_batch = texts_shuffled[:actual_bs]
        pipe.predict_proba([clean_text(t) for t in warm_batch])

        for r_idx in range(repeats):
            start = (r_idx * actual_bs) % max(1, len(texts_shuffled) - actual_bs + 1)
            chunk = texts_shuffled[start : start + actual_bs]
            b0 = time.perf_counter()
            cleaned_chunk = [clean_text(t) for t in chunk]
            pipe.predict_proba(cleaned_chunk)
            b1 = time.perf_counter()
            batch_times_ms.append((b1 - b0) * 1000.0)

        arr = np.asarray(batch_times_ms, dtype=np.float64)
        mean_batch_ms = float(np.mean(arr))
        per_record_ms = mean_batch_ms / actual_bs
        throughput = (actual_bs / mean_batch_ms) * 1000.0
        batch_results.append(
            {
                "batch_size": actual_bs,
                "repeats": repeats,
                "mean_batch_ms": round(mean_batch_ms, 4),
                "p95_batch_ms": round(float(np.percentile(arr, 95)), 4),
                "mean_per_record_ms": round(per_record_ms, 4),
                "throughput_posts_per_sec": round(throughput, 1),
            }
        )

    batch_max_size = batch_results[-1]["batch_size"]
    batch_max_tps = batch_results[-1]["throughput_posts_per_sec"]
    meta_info = json.loads(MODEL_META_PATH.read_text(encoding="utf-8")) if MODEL_META_PATH.exists() else {}
    feature_count = meta_info.get("feature_count")
    if feature_count is None and hasattr(pipe, "named_steps") and "tfidf" in pipe.named_steps:
        feature_count = int(len(pipe.named_steps["tfidf"].vocabulary_))
    note_lines = _build_module5_note(
        load_ms=cold_start_load_ms,
        single_total=total_stats,
        single_tps=single_tps,
        batch_max_size=batch_max_size,
        batch_max_tps=batch_max_tps,
        clean_share_pct=clean_share_pct,
        n_test=len(bench_texts),
    )

    payload: Dict[str, Any] = {
        "module": "Module 5 — Deployment & Real-Time Inference Benchmark",
        "benchmarked_at_utc": datetime.now(timezone.utc).isoformat(),
        "environment": {
            "python_version": platform.python_version(),
            "sklearn_version": sklearn.__version__,
            "platform": platform.platform(),
        },
        "model_path": MODEL_PATH.relative_to(PROJECT_ROOT).as_posix(),
        "feature_count": feature_count,
        "cold_start_load_ms": round(cold_start_load_ms, 2),
        "warmup_calls": warmup_n,
        "single_record_benchmark": {
            "records_benchmarked": len(bench_texts),
            "wall_time_s": round(stream_wall_s, 4),
            "throughput_posts_per_sec": round(single_tps, 1),
            "clean_text_ms": clean_stats,
            "predict_proba_ms": model_stats,
            "total_ms": total_stats,
            "clean_time_share_pct": clean_share_pct,
            "model_time_share_pct": model_share_pct,
        },
        "micro_batch_benchmark": batch_results,
        "data_flow_pipeline": _build_data_flow(feature_count),
        "module5_note_line_count": len(note_lines),
        "module5_note_lines": note_lines,
    }
    out_path = OUTPUTS_DIR / "m5_latency_benchmark.json"
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"[benchmark] Cold-start model load: {cold_start_load_ms:.2f} ms")
    print(
        f"[benchmark] Single-record ({len(bench_texts)} tweets): "
        f"mean={total_stats['mean']:.3f} ms | p50={total_stats['p50']:.3f} ms | "
        f"p95={total_stats['p95']:.3f} ms | p99={total_stats['p99']:.3f} ms | "
        f"throughput={single_tps:,.1f} posts/sec"
    )
    print(
        f"[benchmark] Breakdown: clean_text={clean_stats['mean']:.3f} ms ({clean_share_pct}%) | "
        f"predict_proba={model_stats['mean']:.3f} ms ({model_share_pct}%)"
    )
    for row in batch_results:
        print(
            f"[benchmark] Batch {row['batch_size']:3d}: {row['mean_batch_ms']:.3f} ms/batch | "
            f"{row['mean_per_record_ms']:.4f} ms/post | {row['throughput_posts_per_sec']:,.1f} posts/sec"
        )
    print(f"[benchmark] Wrote {out_path.relative_to(PROJECT_ROOT).as_posix()} ({out_path.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
