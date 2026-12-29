"""Phase 1: Acquire real-world tweet sentiment dataset, build stratified splits,
and generate offline sample files for Module 2 (Image, Audio, ECG).

Run modes:
  --fetch-only  Download raw dataset into data/ (only step needing network).
  (default)     Normalize schema, write dataset_metadata.json, create 70/15/15
                stratified splits, and build Module 2 offline sample files.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import wave
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Tuple

import cv2
import numpy as np
import pandas as pd
import requests
from sklearn.model_selection import train_test_split

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    FALLBACK_DATA_PATH,
    FALLBACK_DATASET_INFO,
    LABEL_ORDER,
    METADATA_PATH,
    PRIMARY_DATASET_INFO,
    PRIMARY_DOWNLOAD_URLS,
    RANDOM_STATE,
    RAW_DATA_PATH,
    SAMPLE_AUDIO_PATH,
    SAMPLE_ECG_PATH,
    SAMPLE_IMAGE_PATH,
    SAMPLE_IMAGE_REF_PATH,
    TEST_PATH,
    TEST_SIZE,
    TRAIN_PATH,
    VAL_PATH,
    VAL_SIZE,
    ensure_dirs,
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch_raw_dataset() -> Tuple[Path, Dict[str, object]]:
    """Download Twitter US Airline Sentiment CSV; fallback to TweetEval if needed."""
    ensure_dirs()
    for candidate, base_info, real_ts in (
        (RAW_DATA_PATH, PRIMARY_DATASET_INFO, True),
        (FALLBACK_DATA_PATH, FALLBACK_DATASET_INFO, False),
    ):
        if candidate.exists() and candidate.stat().st_size > 100_000:
            existing_url = "existing local file"
            if METADATA_PATH.exists():
                try:
                    existing_meta = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
                    existing_url = existing_meta.get("dataset", {}).get("download_url", existing_url)
                except Exception:
                    pass
            return candidate, {
                **base_info,
                "download_url": existing_url,
                "timestamps_are_real": real_ts,
            }

    errors = []
    for url in PRIMARY_DOWNLOAD_URLS:
        try:
            print(f"[download] Trying primary mirror: {url}")
            resp = requests.get(url, timeout=30)
            resp.raise_for_status()
            if len(resp.content) < 500_000 or b"airline_sentiment" not in resp.content[:1024]:
                raise ValueError("Unexpected file content from mirror.")
            RAW_DATA_PATH.write_bytes(resp.content)
            print(f"[download] Saved {RAW_DATA_PATH} ({len(resp.content):,} bytes)")
            return RAW_DATA_PATH, {
                **PRIMARY_DATASET_INFO,
                "download_url": url,
                "timestamps_are_real": True,
            }
        except Exception as exc:  # pragma: no cover - network dependent
            errors.append(f"{url}: {exc}")

    # Fallback: HuggingFace datasets-server rows API for cardiffnlp/tweet_eval (sentiment)
    print("[download] Primary mirrors failed; attempting HuggingFace fallback...")
    try:
        rows = []
        label_map = {0: "negative", 1: "neutral", 2: "positive"}
        for split, max_rows in (("train", 10000), ("validation", 2000), ("test", 2500)):
            offset = 0
            while offset < max_rows:
                length = min(100, max_rows - offset)
                api_url = (
                    "https://datasets-server.huggingface.co/rows"
                    f"?dataset=cardiffnlp%2Ftweet_eval&config=sentiment&split={split}"
                    f"&offset={offset}&length={length}"
                )
                r = requests.get(api_url, timeout=30)
                r.raise_for_status()
                batch = r.json().get("rows", [])
                if not batch:
                    break
                for idx, item in enumerate(batch):
                    row = item["row"]
                    rows.append(
                        {
                            "record_id": f"{split}_{offset + idx}",
                            "text": row["text"],
                            "label": label_map[int(row["label"])],
                            "tweet_created": "",
                            "airline": "general",
                            "negativereason": "",
                            "sentiment_confidence": np.nan,
                            "retweet_count": 0,
                        }
                    )
                offset += len(batch)
        if not rows:
            raise ValueError("HuggingFace returned zero rows.")
        pd.DataFrame(rows).to_csv(FALLBACK_DATA_PATH, index=False, encoding="utf-8")
        print(f"[download] Saved fallback {FALLBACK_DATA_PATH} ({len(rows):,} rows)")
        return FALLBACK_DATA_PATH, {
            **FALLBACK_DATASET_INFO,
            "download_url": "https://datasets-server.huggingface.co/rows (cardiffnlp/tweet_eval)",
            "timestamps_are_real": False,
        }
    except Exception as exc:  # pragma: no cover - network dependent
        errors.append(f"huggingface fallback: {exc}")

    raise RuntimeError("Could not download dataset from any source:\n  - " + "\n  - ".join(errors))


def _to_str_series(series: pd.Series, default: str = "") -> pd.Series:
    return series.astype(object).fillna(default).astype(str)


def load_and_normalize(raw_path: Path) -> Tuple[pd.DataFrame, Dict[str, object]]:
    """Normalize raw CSV into a consistent schema used across Modules 1-6."""
    df_raw = pd.read_csv(raw_path, encoding="utf-8", dtype={"tweet_id": str, "record_id": str})
    raw_row_count = int(len(df_raw))
    raw_columns = list(df_raw.columns)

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
        timestamps_real = True
        info = dict(PRIMARY_DATASET_INFO)
    elif {"text", "label"}.issubset(df_raw.columns):
        df = df_raw.copy()
        df["text"] = _to_str_series(df["text"])
        if "record_id" not in df.columns:
            df["record_id"] = [f"rec_{i}" for i in range(len(df))]
        else:
            df["record_id"] = _to_str_series(df["record_id"])
        if "tweet_created" in df.columns and "event_time" not in df.columns:
            df["event_time"] = _to_str_series(df["tweet_created"])
        elif "event_time" not in df.columns:
            df["event_time"] = ""
        else:
            df["event_time"] = _to_str_series(df["event_time"])
        df["label"] = _to_str_series(df["label"]).str.strip().str.lower()
        for col, default in (
            ("airline", "general"),
            ("negativereason", ""),
            ("sentiment_confidence", np.nan),
            ("retweet_count", 0),
        ):
            if col not in df.columns:
                df[col] = default
        timestamps_real = False
        info = dict(FALLBACK_DATASET_INFO)
    else:
        raise ValueError(f"Unrecognized CSV schema in {raw_path}: {raw_columns}")

    # Clean empty texts and invalid labels
    valid_mask = df["text"].str.strip().ne("") & df["label"].isin(LABEL_ORDER)
    dropped_invalid = int((~valid_mask).sum())
    df = df.loc[valid_mask].reset_index(drop=True)

    # Sort synthetic timestamps sequentially if fallback dataset has no real timestamps
    if not timestamps_real or df["event_time"].str.strip().eq("").all():
        synthetic_ts = pd.date_range("2026-01-01 09:00:00", periods=len(df), freq="15s", tz="UTC")
        df["event_time"] = synthetic_ts.strftime("%Y-%m-%d %H:%M:%S %z")
        timestamps_real = False

    # Report & remove duplicate IDs / exact duplicate texts to prevent train-test leakage
    # Prefer the highest annotator confidence row when resolving duplicate records.
    duplicate_id_count = int(df["record_id"].duplicated().sum())
    duplicate_text_count_raw = int(df["text"].duplicated().sum())
    df = df.sort_values(
        by=["sentiment_confidence", "event_time"],
        ascending=[False, True],
        na_position="last",
    )
    df = df.drop_duplicates(subset=["record_id"], keep="first")
    df = df.drop_duplicates(subset=["text"], keep="first")
    df = df.reset_index(drop=True)
    removed_duplicates = raw_row_count - dropped_invalid - int(len(df))

    resolved_raw = raw_path.resolve()
    try:
        raw_file_rel = resolved_raw.relative_to(PROJECT_ROOT.resolve()).as_posix()
    except ValueError:
        raw_file_rel = raw_path.name

    meta = {
        **info,
        "raw_file": raw_file_rel,
        "raw_row_count": raw_row_count,
        "raw_columns": raw_columns,
        "dropped_invalid_rows": dropped_invalid,
        "duplicate_id_count": duplicate_id_count,
        "duplicate_text_count": duplicate_text_count_raw,
        "removed_duplicate_rows": removed_duplicates,
        "clean_row_count": int(len(df)),
        "timestamps_are_real": timestamps_real,
        "sha256": sha256_file(raw_path),
    }
    return df, meta


def create_stratified_splits(df: pd.DataFrame) -> Dict[str, Dict[str, object]]:
    """Create reproducible 70% train / 15% val / 15% unseen test stratified splits."""
    train_val_df, test_df = train_test_split(
        df,
        test_size=TEST_SIZE,
        stratify=df["label"],
        random_state=RANDOM_STATE,
    )
    val_relative = VAL_SIZE / (1.0 - TEST_SIZE)
    train_df, val_df = train_test_split(
        train_val_df,
        test_size=val_relative,
        stratify=train_val_df["label"],
        random_state=RANDOM_STATE,
    )

    train_df = train_df.reset_index(drop=True)
    val_df = val_df.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)

    # Disjointness assertions across splits
    assert len(train_df) + len(val_df) + len(test_df) == len(df)
    for name_a, df_a, name_b, df_b in (
        ("train", train_df, "val", val_df),
        ("train", train_df, "test", test_df),
        ("val", val_df, "test", test_df),
    ):
        assert set(df_a["record_id"]).isdisjoint(df_b["record_id"]), f"Shared record_id: {name_a}/{name_b}"
        assert set(df_a["text"]).isdisjoint(df_b["text"]), f"Shared text: {name_a}/{name_b}"

    train_df.to_csv(TRAIN_PATH, index=False, encoding="utf-8")
    val_df.to_csv(VAL_PATH, index=False, encoding="utf-8")
    test_df.to_csv(TEST_PATH, index=False, encoding="utf-8")

    summary: Dict[str, Dict[str, object]] = {}
    for name, part in (("train", train_df), ("val", val_df), ("test", test_df)):
        counts = part["label"].value_counts().reindex(LABEL_ORDER, fill_value=0).to_dict()
        summary[name] = {
            "rows": int(len(part)),
            "pct": round(100.0 * len(part) / len(df), 2),
            "class_counts": {k: int(v) for k, v in counts.items()},
        }
    return summary


def generate_sample_image() -> Dict[str, object]:
    """Generate a deterministic 256x256 RGB benchmark image with realistic noise."""
    rng = np.random.default_rng(RANDOM_STATE)
    h, w = 256, 256
    yy, xx = np.mgrid[0:h, 0:w]

    # Smooth sky/horizon background gradient (BGR for OpenCV)
    clean = np.zeros((h, w, 3), dtype=np.uint8)
    clean[:, :, 0] = np.clip(200 - 0.35 * yy, 0, 255).astype(np.uint8)
    clean[:, :, 1] = np.clip(160 - 0.25 * yy + 0.15 * xx, 0, 255).astype(np.uint8)
    clean[:, :, 2] = np.clip(95 + 0.45 * yy, 0, 255).astype(np.uint8)

    # Crisp geometric landmarks for visible edge preservation during denoising
    cv2.rectangle(clean, (24, 150), (112, 232), (65, 110, 195), thickness=-1)
    cv2.rectangle(clean, (24, 150), (112, 232), (30, 50, 95), thickness=3)
    cv2.circle(clean, (186, 78), 38, (60, 215, 245), thickness=-1)
    polygon_pts = np.array([[130, 232], [190, 132], [240, 232]], dtype=np.int32)
    cv2.fillPoly(clean, [polygon_pts], (70, 155, 85))
    cv2.putText(clean, "ELC", (38, 200), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (245, 245, 245), 3)

    # Add moderate Gaussian noise + sparse salt-and-pepper impulses
    noisy = clean.astype(np.float32) + rng.normal(0.0, 18.0, size=clean.shape)
    noisy = np.clip(noisy, 0, 255)
    sp_mask = rng.random((h, w))
    noisy[sp_mask < 0.015] = 0.0
    noisy[sp_mask > 0.985] = 255.0
    noisy_u8 = noisy.astype(np.uint8)

    cv2.imwrite(str(SAMPLE_IMAGE_REF_PATH), clean)
    cv2.imwrite(str(SAMPLE_IMAGE_PATH), noisy_u8)
    return {
        "file": SAMPLE_IMAGE_PATH.relative_to(PROJECT_ROOT).as_posix(),
        "reference_file": SAMPLE_IMAGE_REF_PATH.relative_to(PROJECT_ROOT).as_posix(),
        "type": "Synthetic RGB benchmark image (256x256) with Gaussian + salt-and-pepper noise",
        "shape": [h, w, 3],
    }


def generate_sample_audio() -> Dict[str, object]:
    """Generate a deterministic 3.0 s stereo 44.1 kHz WAV with silence & hiss."""
    rng = np.random.default_rng(RANDOM_STATE)
    sr = 44100
    duration_s = 3.0
    n_samples = int(sr * duration_s)
    t = np.linspace(0.0, duration_s, n_samples, endpoint=False)

    # Speech-like harmonic envelope active between 0.45 s and 2.55 s
    active = np.zeros(n_samples, dtype=np.float64)
    bursts = [(0.45, 0.95, 220.0), (1.05, 1.75, 293.66), (1.85, 2.55, 261.63)]
    for start, end, f0 in bursts:
        idx = (t >= start) & (t <= end)
        local_t = t[idx] - start
        dur = end - start
        env = np.sin(np.pi * local_t / dur) ** 0.7
        sig = (
            0.55 * np.sin(2 * np.pi * f0 * local_t)
            + 0.28 * np.sin(2 * np.pi * 2 * f0 * local_t)
            + 0.14 * np.sin(2 * np.pi * 3 * f0 * local_t)
            + 0.08 * np.sin(2 * np.pi * 4 * f0 * local_t)
        )
        active[idx] = env * sig

    # Stereo channels with mild panning + high-frequency background hiss
    hiss = rng.normal(0.0, 0.035, size=n_samples)
    left = np.clip(0.85 * active + hiss, -0.98, 0.98)
    right = np.clip(0.65 * active + rng.normal(0.0, 0.035, size=n_samples), -0.98, 0.98)

    stereo = np.stack([left, right], axis=1)
    pcm16 = (stereo * 32767.0).astype("<i2")

    with wave.open(str(SAMPLE_AUDIO_PATH), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm16.tobytes())

    return {
        "file": SAMPLE_AUDIO_PATH.relative_to(PROJECT_ROOT).as_posix(),
        "type": "Synthetic stereo harmonic benchmark WAV (leading/trailing silence + noise)",
        "sample_rate_hz": sr,
        "channels": 2,
        "duration_s": duration_s,
    }


def _gaussian_wave(phase: np.ndarray, center: float, width: float, amp: float) -> np.ndarray:
    return amp * np.exp(-0.5 * ((phase - center) / width) ** 2)


def generate_sample_ecg() -> Dict[str, object]:
    """Generate a deterministic 10 s synthetic PQRST ECG signal at 250 Hz with artifacts."""
    rng = np.random.default_rng(RANDOM_STATE)
    fs = 250
    duration_s = 10.0
    n_samples = int(fs * duration_s)
    t = np.arange(n_samples) / fs

    # Periodic heartbeat (~72 BPM -> 1.2 Hz)
    heart_rate_hz = 1.2
    phase = (t * heart_rate_hz) % 1.0
    clean_ecg = (
        _gaussian_wave(phase, 0.16, 0.025, 0.14)   # P wave
        + _gaussian_wave(phase, 0.27, 0.010, -0.16)  # Q wave
        + _gaussian_wave(phase, 0.30, 0.012, 1.15)   # R peak
        + _gaussian_wave(phase, 0.33, 0.011, -0.28)  # S wave
        + _gaussian_wave(phase, 0.56, 0.048, 0.32)   # T wave
    )

    # Realistic physiological artifacts: baseline wander + 50 Hz powerline hum + EMG noise
    baseline_wander = 0.25 * np.sin(2 * np.pi * 0.22 * t)
    powerline_50hz = 0.18 * np.sin(2 * np.pi * 50.0 * t)
    emg_noise = rng.normal(0.0, 0.06, size=n_samples)
    raw_ecg = clean_ecg + baseline_wander + powerline_50hz + emg_noise

    ecg_df = pd.DataFrame(
        {
            "time_s": np.round(t, 4),
            "raw_ecg_mv": np.round(raw_ecg, 6),
            "clean_ecg_mv": np.round(clean_ecg, 6),
        }
    )
    ecg_df.to_csv(SAMPLE_ECG_PATH, index=False, encoding="utf-8")
    return {
        "file": SAMPLE_ECG_PATH.relative_to(PROJECT_ROOT).as_posix(),
        "type": "Synthetic PQRST ECG benchmark signal (~72 BPM) with 0.22 Hz drift, 50 Hz hum, and EMG noise",
        "sample_rate_hz": fs,
        "duration_s": duration_s,
        "samples": n_samples,
    }


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(description="Phase 1 dataset download & preparation.")
    parser.add_argument(
        "--fetch-only",
        action="store_true",
        help="Only download the raw dataset file without generating splits/samples.",
    )
    args = parser.parse_args()

    ensure_dirs()
    raw_path, fetch_meta = fetch_raw_dataset()
    if args.fetch_only:
        print(f"[phase1] Fetch complete: {raw_path}")
        return

    df, norm_meta = load_and_normalize(raw_path)
    split_summary = create_stratified_splits(df)

    image_meta = generate_sample_image()
    audio_meta = generate_sample_audio()
    ecg_meta = generate_sample_ecg()

    metadata = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": {
            **norm_meta,
            "download_url": fetch_meta.get("download_url", "local file"),
        },
        "splits": split_summary,
        "module2_samples": {
            "image": image_meta,
            "audio": audio_meta,
            "ecg": ecg_meta,
            "note": (
                "Main textual dataset is real-world social media data. Image, Audio, and ECG "
                "assets are deterministic synthetic benchmark samples stored locally so Module 2 "
                "preprocessing demos run 100% offline with measurable reference SNR/PSNR."
            ),
        },
    }
    METADATA_PATH.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"[phase1] Wrote metadata: {METADATA_PATH}")
    print(f"[phase1] Dataset rows: {norm_meta['clean_row_count']:,} (dropped invalid: {norm_meta['dropped_invalid_rows']})")
    for split_name, info in split_summary.items():
        print(f"[phase1] Split {split_name:5s}: {info['rows']:,} ({info['pct']}%) -> {info['class_counts']}")
    print("[phase1] Module 2 offline samples generated cleanly.")


if __name__ == "__main__":
    main()
