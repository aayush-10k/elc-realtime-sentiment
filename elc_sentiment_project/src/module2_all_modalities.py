"""Phase 3 — Module 2: Preprocessing Data for All Four Modalities.

Runs 100% offline strictly on local project files:
  - Text  : data/splits/train.csv         -> outputs/m2_text_demo.json
  - Image : data/samples/sample_image.png -> outputs/m2_image_preprocessing.png
  - Audio : data/samples/sample_audio.wav -> outputs/m2_audio_preprocessing.png
  - ECG   : data/samples/sample_ecg.csv   -> outputs/m2_ecg_preprocessing.png
  - Stats : all 4 modalities summary      -> outputs/m2_summary.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import cv2
import librosa
import librosa.display
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import signal
from sklearn.feature_extraction.text import TfidfVectorizer

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    OUTPUTS_DIR,
    RANDOM_STATE,
    SAMPLE_AUDIO_PATH,
    SAMPLE_ECG_PATH,
    SAMPLE_IMAGE_PATH,
    SAMPLE_IMAGE_REF_PATH,
    TRAIN_PATH,
    ensure_dirs,
)
from src.preprocessing import clean_text, preprocess_steps

BLUE = "#0072B2"
ORANGE = "#D55E00"
GREEN = "#009E73"
GOLD = "#E69F00"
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
            "font.size": 9.5,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
        }
    )


def _mse(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))


def _psnr(a: np.ndarray, b: np.ndarray, data_range: float = 1.0) -> float:
    err = _mse(a, b)
    if err <= 1e-12:
        return float("inf")
    return float(10.0 * np.log10((data_range ** 2) / err))


def _snr_db(clean: np.ndarray, estimate: np.ndarray) -> float:
    noise = estimate - clean
    sig_pow = float(np.mean(clean ** 2))
    noise_pow = float(np.mean(noise ** 2))
    if noise_pow <= 1e-12:
        return float("inf")
    return float(10.0 * np.log10(sig_pow / noise_pow))


def _select_demo_tweets(train_df: pd.DataFrame) -> pd.DataFrame:
    """Pick 5 rich, varied real tweets from train.csv (2 neg, 1 neu, 2 pos)."""
    rng = np.random.default_rng(RANDOM_STATE)
    targets = [("negative", 2), ("neutral", 1), ("positive", 2)]
    chosen_indices: List[int] = []
    used_texts = set()

    for label, count in targets:
        sub = train_df.loc[train_df["label"] == label].copy()
        sub["has_url"] = sub["text"].str.contains(r"https?://", regex=True)
        sub["has_tag"] = sub["text"].str.contains(r"#\w+", regex=True)
        sub["has_neg"] = sub["text"].str.contains(r"\b(?:not|no|never|n't)\b", case=False, regex=True)
        sub["len"] = sub["text"].str.len()
        sub["score"] = sub["has_url"].astype(int) + sub["has_tag"].astype(int) + sub["has_neg"].astype(int)

        pool = sub.loc[sub["len"].between(60, 145) & (sub["score"] >= 2)]
        if len(pool) < count:
            pool = sub.loc[sub["len"].between(50, 145) & (sub["score"] >= 1)]
        if len(pool) < count:
            pool = sub

        order = rng.permutation(pool.index.to_numpy(copy=True))
        picked = 0
        for idx in order:
            txt = str(train_df.loc[idx, "text"])
            if txt in used_texts:
                continue
            chosen_indices.append(int(idx))
            used_texts.add(txt)
            picked += 1
            if picked >= count:
                break

    return train_df.loc[chosen_indices].reset_index(drop=True)


def run_text_modality() -> Dict[str, Any]:
    """Demonstrate all 4 text preprocessing steps + TF-IDF numerical conversion."""
    train_df = pd.read_csv(TRAIN_PATH, encoding="utf-8", dtype={"record_id": str})
    train_df["text"] = train_df["text"].astype(object).fillna("").astype(str)
    train_df["label"] = train_df["label"].astype(object).fillna("").astype(str)

    cleaned_corpus = [clean_text(t) for t in train_df["text"].tolist()]
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), max_features=15000, min_df=2, sublinear_tf=True)
    X_corpus = vectorizer.fit_transform(cleaned_corpus)
    feature_names = np.asarray(vectorizer.get_feature_names_out())

    n_rows, n_cols = X_corpus.shape
    nnz = int(X_corpus.nnz)
    sparsity_pct = round(100.0 * (1.0 - nnz / (n_rows * n_cols)), 4)

    demo_df = _select_demo_tweets(train_df)
    demo_records: List[Dict[str, Any]] = []
    demo_cleaned: List[str] = []

    for _, row in demo_df.iterrows():
        raw = str(row["text"])
        steps = preprocess_steps(raw)
        demo_cleaned.append(str(steps["cleaned_text"]))
        vec = vectorizer.transform([steps["cleaned_text"]])
        nz_idx = vec.indices
        nz_vals = vec.data
        top_order = np.argsort(nz_vals)[::-1][:8]
        top_terms = [
            {"term": str(feature_names[nz_idx[i]]), "tfidf_weight": round(float(nz_vals[i]), 4)}
            for i in top_order
        ]
        demo_records.append(
            {
                "record_id": str(row["record_id"]),
                "label": str(row["label"]),
                "airline": str(row["airline"]),
                "step1_raw": steps["raw"],
                "step2_lowercased_noise_removed": steps["noise_removed_lowercased"],
                "step3a_tokens": steps["tokens"],
                "step3b_removed_stopwords": steps["removed_stopwords"],
                "step3c_after_stopword_removal": steps["stopwords_removed"],
                "step3d_lemmatized_tokens": steps["lemmatized"],
                "step4_cleaned_text": steps["cleaned_text"],
                "step5_tfidf": {
                    "vector_length": int(n_cols),
                    "nonzero_features": int(len(nz_idx)),
                    "top_weighted_terms": top_terms,
                },
            }
        )

    # Compact 5-sample TF-IDF matrix view (easy to inspect directly)
    demo_vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
    X_demo = demo_vec.fit_transform(demo_cleaned)
    demo_sparsity = round(100.0 * (1.0 - X_demo.nnz / (X_demo.shape[0] * X_demo.shape[1])), 2)

    payload = {
        "modality": "Textual Data",
        "source_file": TRAIN_PATH.relative_to(PROJECT_ROOT).as_posix(),
        "techniques_applied": [
            "Lowercasing, HTML unescaping, URL/@mention removal, hashtag '#' stripping, contraction expansion (incl. curly apostrophes)",
            "Punctuation, digit, emoji, and English stopword removal (negations preserved in MODEL_STOPWORDS)",
            "Alphabetic tokenization and rule-based lemmatization",
            "Numerical conversion via TF-IDF (unigrams + bigrams, sublinear_tf=True)",
        ],
        "corpus_tfidf_stats": {
            "documents": int(n_rows),
            "vocabulary_size": int(n_cols),
            "nonzero_entries": nnz,
            "sparsity_pct": sparsity_pct,
        },
        "demo_5_matrix_stats": {
            "shape": [int(X_demo.shape[0]), int(X_demo.shape[1])],
            "nonzero_entries": int(X_demo.nnz),
            "sparsity_pct": demo_sparsity,
        },
        "samples": demo_records,
    }
    out_json = OUTPUTS_DIR / "m2_text_demo.json"
    out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    return {
        "source": payload["source_file"],
        "samples_demonstrated": len(demo_records),
        "corpus_tfidf_shape": [int(n_rows), int(n_cols)],
        "corpus_tfidf_nonzero": nnz,
        "corpus_tfidf_sparsity_pct": sparsity_pct,
        "demo_5_tfidf_shape": [int(X_demo.shape[0]), int(X_demo.shape[1])],
        "demo_5_tfidf_sparsity_pct": demo_sparsity,
        "output_json": out_json.relative_to(PROJECT_ROOT).as_posix(),
    }


def run_image_modality() -> Dict[str, Any]:
    """Demonstrate resize/normalize, grayscale, Gaussian & Median denoising, augmentation."""
    bgr_noisy = cv2.imread(str(SAMPLE_IMAGE_PATH), cv2.IMREAD_COLOR)
    bgr_clean = cv2.imread(str(SAMPLE_IMAGE_REF_PATH), cv2.IMREAD_COLOR)
    if bgr_noisy is None or bgr_clean is None:
        raise FileNotFoundError("Missing sample image or reference image in data/samples/.")

    rgb_noisy = cv2.cvtColor(bgr_noisy, cv2.COLOR_BGR2RGB)
    rgb_clean = cv2.cvtColor(bgr_clean, cv2.COLOR_BGR2RGB)

    # 1. Resize to 128x128 & normalize to [0.0, 1.0]
    target_size = (128, 128)
    resized_u8 = cv2.resize(rgb_noisy, target_size, interpolation=cv2.INTER_AREA)
    clean_resized_u8 = cv2.resize(rgb_clean, target_size, interpolation=cv2.INTER_AREA)
    norm = resized_u8.astype(np.float32) / 255.0
    clean_norm = clean_resized_u8.astype(np.float32) / 255.0

    # 2. Grayscale conversion
    gray_u8 = cv2.cvtColor(resized_u8, cv2.COLOR_RGB2GRAY)
    gray_norm = gray_u8.astype(np.float32) / 255.0
    clean_gray_norm = cv2.cvtColor(clean_resized_u8, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0

    # 3. Denoising: Gaussian filter & Median filter (both on normalized RGB)
    gauss_u8 = cv2.GaussianBlur(resized_u8, (5, 5), sigmaX=1.2)
    gauss_norm = gauss_u8.astype(np.float32) / 255.0

    median_u8 = cv2.medianBlur(resized_u8, 3)
    median_norm = median_u8.astype(np.float32) / 255.0

    # 4. Simple augmentations on the Median-denoised image
    flipped = cv2.flip(median_norm, 1)
    h, w = median_norm.shape[:2]
    rot_mat = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle=12.0, scale=1.0)
    rotated_flip = cv2.warpAffine(flipped, rot_mat, (w, h), borderMode=cv2.BORDER_REFLECT_101)
    brightened = np.clip(median_norm + 0.20, 0.0, 1.0)

    # Quantitative metrics vs clean resized reference
    noisy_mse, noisy_psnr = _mse(norm, clean_norm), _psnr(norm, clean_norm, 1.0)
    gauss_mse, gauss_psnr = _mse(gauss_norm, clean_norm), _psnr(gauss_norm, clean_norm, 1.0)
    median_mse, median_psnr = _mse(median_norm, clean_norm), _psnr(median_norm, clean_norm, 1.0)
    gray_noisy_var = float(np.var(gray_norm - clean_gray_norm))
    gray_median_var = float(np.var((cv2.medianBlur(gray_u8, 3).astype(np.float32) / 255.0) - clean_gray_norm))
    var_reduction_pct = round(100.0 * (1.0 - gray_median_var / gray_noisy_var), 2)

    # Plot 2x4 grid
    fig, axes = plt.subplots(2, 4, figsize=(15.0, 7.9))
    panels = [
        (rgb_noisy, f"1. Raw Noisy\n{rgb_noisy.shape[1]}×{rgb_noisy.shape[0]} RGB (uint8)", None),
        (rgb_clean, f"2. Clean Reference\n{rgb_clean.shape[1]}×{rgb_clean.shape[0]} RGB (eval ref)", None),
        (norm, f"3. Resized & Normalized\n128×128, [0, 1] | PSNR {noisy_psnr:.2f} dB", None),
        (gray_norm, "4. Grayscale\n128×128, 1 ch [0, 1]", "gray"),
        (gauss_norm, f"5. Gaussian Filter (5×5, σ=1.2)\nMSE {gauss_mse:.5f} | PSNR {gauss_psnr:.2f} dB", None),
        (median_norm, f"6. Median Filter (3×3)\nMSE {median_mse:.5f} | PSNR {median_psnr:.2f} dB", None),
        (rotated_flip, "7. Augmented: Flip + 12° Rot.\nApplied after Median denoise", None),
        (brightened, "8. Augmented: Brightness +0.20\nClipped to [0.0, 1.0]", None),
    ]
    for ax, (img, title, cmap) in zip(axes.flat, panels):
        if cmap:
            ax.imshow(img, cmap=cmap, vmin=0.0, vmax=1.0)
        else:
            ax.imshow(img)
        ax.set_title(title, fontsize=9.8, fontweight="bold", pad=7)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)

    fig.suptitle(
        "Module 2 — Image Preprocessing Pipeline (Resize, Normalize, Grayscale, Denoise & Augment)",
        fontsize=14.0,
        fontweight="bold",
        y=0.975,
    )
    fig.tight_layout(rect=[0, 0.01, 1, 0.935], h_pad=2.0, w_pad=1.2)
    out_png = OUTPUTS_DIR / "m2_image_preprocessing.png"
    fig.savefig(out_png, dpi=DPI)
    plt.close(fig)

    return {
        "source": SAMPLE_IMAGE_PATH.relative_to(PROJECT_ROOT).as_posix(),
        "reference_source": SAMPLE_IMAGE_REF_PATH.relative_to(PROJECT_ROOT).as_posix(),
        "original_shape": list(rgb_noisy.shape),
        "resized_shape": list(norm.shape),
        "grayscale_shape": list(gray_norm.shape),
        "normalized_range": [round(float(norm.min()), 4), round(float(norm.max()), 4)],
        "noisy_vs_clean": {"mse": round(noisy_mse, 6), "psnr_db": round(noisy_psnr, 2)},
        "gaussian_filter": {"kernel": [5, 5], "sigma": 1.2, "mse": round(gauss_mse, 6), "psnr_db": round(gauss_psnr, 2)},
        "median_filter": {"kernel": 3, "mse": round(median_mse, 6), "psnr_db": round(median_psnr, 2)},
        "grayscale_median_noise_var_reduction_pct": var_reduction_pct,
        "augmentations": ["horizontal_flip", "rotation_+12deg", "brightness_+0.20"],
        "output_png": out_png.relative_to(PROJECT_ROOT).as_posix(),
    }


def run_audio_modality() -> Dict[str, Any]:
    """Demonstrate stereo->mono, resample 16 kHz, trim/slice, bandpass filter, Mel-Spec & MFCC."""
    y_stereo, sr_orig = librosa.load(str(SAMPLE_AUDIO_PATH), sr=None, mono=False)
    if y_stereo.ndim == 1:
        y_stereo = np.vstack([y_stereo, y_stereo])
    orig_channels, orig_samples = y_stereo.shape
    orig_duration_s = orig_samples / sr_orig

    # 1. Stereo -> Mono & Resample 44.1 kHz -> 16 kHz
    target_sr = 16000
    y_mono_orig = librosa.to_mono(y_stereo)
    y_mono_16k = librosa.resample(y=y_mono_orig, orig_sr=sr_orig, target_sr=target_sr)

    # 2. Bandpass noise filter (100–2500 Hz) BEFORE trim/slice to avoid edge transients
    sos_bp = signal.butter(4, [100.0, 2500.0], btype="bandpass", fs=target_sr, output="sos")
    y_filtered_full = signal.sosfiltfilt(sos_bp, y_mono_16k)

    # 3. Silence trimming (using raw trim bounds for consistent comparison) & fixed 2.0 s slicing
    y_trimmed, trim_idx = librosa.effects.trim(y_mono_16k, top_db=22)
    y_filtered_trimmed = y_filtered_full[trim_idx[0] : trim_idx[1]]
    slice_len = int(2.0 * target_sr)
    if len(y_trimmed) >= slice_len:
        y_sliced = y_trimmed[:slice_len]
        y_filtered_slice = y_filtered_trimmed[:slice_len]
    else:
        y_sliced = np.pad(y_trimmed, (0, slice_len - len(y_trimmed)))
        y_filtered_slice = np.pad(y_filtered_trimmed, (0, slice_len - len(y_filtered_trimmed)))

    # Noise-floor reduction estimate measured strictly in the leading/trailing silence (0-0.35s & 2.65-3.0s)
    t_16k = np.arange(len(y_mono_16k)) / target_sr
    sil_mask = (t_16k < 0.35) | (t_16k > 2.65)
    act_mask = (t_16k >= 0.45) & (t_16k <= 2.55)
    noise_rms_before = float(np.sqrt(np.mean(y_mono_16k[sil_mask] ** 2)))
    noise_rms_after = float(np.sqrt(np.mean(y_filtered_full[sil_mask] ** 2)))
    act_rms_before = float(np.sqrt(np.mean(y_mono_16k[act_mask] ** 2)))
    act_rms_after = float(np.sqrt(np.mean(y_filtered_full[act_mask] ** 2)))
    snr_before_db = round(float(20.0 * np.log10(act_rms_before / noise_rms_before)), 2)
    snr_after_db = round(float(20.0 * np.log10(act_rms_after / noise_rms_after)), 2)
    trim_reduction_pct = round(100.0 * (1.0 - len(y_trimmed) / len(y_mono_16k)), 2)

    # 4. Feature extraction: Log-Mel Spectrogram & 13 MFCCs
    mel_spec = librosa.feature.melspectrogram(y=y_filtered_slice, sr=target_sr, n_mels=64, fmax=target_sr // 2)
    mel_db = librosa.power_to_db(mel_spec, ref=np.max)
    mfccs = librosa.feature.mfcc(y=y_filtered_slice, sr=target_sr, n_mfcc=13)

    # Plot 2x2 grid
    fig, axes = plt.subplots(2, 2, figsize=(14.2, 8.8))
    ax_raw, ax_proc, ax_mel, ax_mfcc = axes.flat

    t_orig = np.arange(orig_samples) / sr_orig
    ax_raw.plot(t_orig, y_stereo[0], color=BLUE, alpha=0.72, linewidth=0.55, label="Left ch")
    ax_raw.plot(t_orig, y_stereo[1], color=ORANGE, alpha=0.55, linewidth=0.55, label="Right ch")
    ax_raw.axvline(trim_idx[0] / target_sr, color=GOLD, linestyle="--", linewidth=1.6, label="Trim bounds")
    ax_raw.axvline(trim_idx[1] / target_sr, color=GOLD, linestyle="--", linewidth=1.6)
    ax_raw.set_xlabel("Time (s)")
    ax_raw.set_ylabel("Amplitude")
    ax_raw.set_title(f"1. Raw Stereo Waveform ({sr_orig:,} Hz, {orig_channels} ch, {orig_duration_s:.2f} s)")
    ax_raw.legend(loc="upper right", fontsize=8.0, frameon=True, facecolor="white", edgecolor="#CFD6DF")

    t_slice = np.arange(len(y_sliced)) / target_sr
    ax_proc.plot(t_slice, y_sliced, color="#9AA5B1", alpha=0.65, linewidth=0.65, label="Trimmed/sliced (unfiltered)")
    ax_proc.plot(t_slice, y_filtered_slice, color=GREEN, alpha=0.88, linewidth=0.7, label="Bandpass 100–2500 Hz")
    ax_proc.set_xlabel("Time (s)")
    ax_proc.set_ylabel("Amplitude")
    ax_proc.set_title(
        f"2. Mono {target_sr:,} Hz → Trimmed, Filtered & Sliced (2.00 s)\n"
        f"SNR est.: {snr_before_db:.1f} → {snr_after_db:.1f} dB (+{snr_after_db - snr_before_db:.1f} dB)"
    )
    ax_proc.legend(loc="upper right", fontsize=8.0, frameon=True, facecolor="white", edgecolor="#CFD6DF")

    img_mel = librosa.display.specshow(
        mel_db, sr=target_sr, x_axis="time", y_axis="mel", fmax=target_sr // 2, cmap="magma", ax=ax_mel
    )
    ax_mel.set_title(f"3. Log-Mel Spectrogram (64 Mels, shape {mel_db.shape[0]}×{mel_db.shape[1]})")
    ax_mel.grid(False)
    cbar_mel = fig.colorbar(img_mel, ax=ax_mel, format="%+2.0f dB")
    cbar_mel.ax.tick_params(labelsize=8.0)

    img_mfcc = librosa.display.specshow(mfccs, sr=target_sr, x_axis="time", cmap="coolwarm", ax=ax_mfcc)
    ax_mfcc.set_ylabel("MFCC Index")
    ax_mfcc.set_yticks(np.arange(0, 13, 2))
    ax_mfcc.set_yticklabels([str(i + 1) for i in range(0, 13, 2)])
    ax_mfcc.set_title(f"4. MFCC Features (13 Coeffs, shape {mfccs.shape[0]}×{mfccs.shape[1]})")
    ax_mfcc.grid(False)
    cbar_mfcc = fig.colorbar(img_mfcc, ax=ax_mfcc)
    cbar_mfcc.ax.tick_params(labelsize=8.0)

    fig.suptitle(
        "Module 2 — Audio Preprocessing Pipeline (Mono/Resample, Trim/Slice, Bandpass, Mel-Spec & MFCC)",
        fontsize=13.8,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=[0, 0.01, 1, 0.94], h_pad=2.5, w_pad=2.0)
    out_png = OUTPUTS_DIR / "m2_audio_preprocessing.png"
    fig.savefig(out_png, dpi=DPI)
    plt.close(fig)

    return {
        "source": SAMPLE_AUDIO_PATH.relative_to(PROJECT_ROOT).as_posix(),
        "original_sample_rate_hz": int(sr_orig),
        "original_channels": int(orig_channels),
        "original_duration_s": round(float(orig_duration_s), 3),
        "resampled_rate_hz": target_sr,
        "mono_samples_16k": int(len(y_mono_16k)),
        "trimmed_samples": int(len(y_trimmed)),
        "trimmed_duration_s": round(float(len(y_trimmed) / target_sr), 3),
        "trim_reduction_pct": trim_reduction_pct,
        "sliced_duration_s": round(float(len(y_sliced) / target_sr), 3),
        "bandpass_hz": [100, 2500],
        "silence_floor_snr_before_db": snr_before_db,
        "silence_floor_snr_after_db": snr_after_db,
        "snr_gain_db": round(snr_after_db - snr_before_db, 2),
        "mel_spectrogram_shape": [int(mel_db.shape[0]), int(mel_db.shape[1])],
        "mfcc_shape": [int(mfccs.shape[0]), int(mfccs.shape[1])],
        "output_png": out_png.relative_to(PROJECT_ROOT).as_posix(),
    }


def run_ecg_modality() -> Dict[str, Any]:
    """Demonstrate bandpass + 50 Hz notch, z-score norm, moving average, and windowing."""
    ecg_df = pd.read_csv(SAMPLE_ECG_PATH)
    t = ecg_df["time_s"].to_numpy(dtype=np.float64)
    raw = ecg_df["raw_ecg_mv"].to_numpy(dtype=np.float64)
    clean_ref = ecg_df["clean_ecg_mv"].to_numpy(dtype=np.float64)

    fs = float(round(1.0 / np.median(np.diff(t))))
    duration_s = float(len(t) / fs)

    # 1. Bandpass filter (0.5–40 Hz) + 50 Hz notch filter (Q=30)
    sos_bp = signal.butter(4, [0.5, 40.0], btype="bandpass", fs=fs, output="sos")
    bp_sig = signal.sosfiltfilt(sos_bp, raw)

    b_notch, a_notch = signal.iirnotch(50.0, Q=30.0, fs=fs)
    filtered = signal.filtfilt(b_notch, a_notch, bp_sig)

    # 2. Z-score normalization
    filt_mean = float(np.mean(filtered))
    filt_std = float(np.std(filtered))
    z_sig = (filtered - filt_mean) / filt_std
    clean_z = (clean_ref - np.mean(clean_ref)) / np.std(clean_ref)

    # 3. Moving-average smoothing (3 samples = 12 ms at 250 Hz, preserves sharp R-peaks)
    ma_window = 3
    kernel = np.ones(ma_window) / ma_window
    smoothed = np.convolve(z_sig, kernel, mode="same")

    # 4. Fixed-length window segmentation (2.0 s = 500 samples, 50% overlap -> step 250)
    win_len = int(2.0 * fs)
    step = win_len // 2
    windows = np.stack(
        [smoothed[start : start + win_len] for start in range(0, len(smoothed) - win_len + 1, step)],
        axis=0,
    )

    # Remove DC offset when evaluating a 0.5 Hz high-pass/bandpass filter (apples-to-apples AC SNR)
    clean_ac = clean_ref - np.mean(clean_ref)
    raw_ac = raw - np.mean(raw)
    filt_ac = filtered - np.mean(filtered)

    snr_raw_mv_db = round(_snr_db(clean_ref, raw), 2)
    snr_raw_ac_db = round(_snr_db(clean_ac, raw_ac), 2)
    snr_filt_ac_db = round(_snr_db(clean_ac, filt_ac), 2)
    snr_filt_z_db = round(_snr_db(clean_z, z_sig), 2)
    snr_smooth_z_db = round(_snr_db(clean_z, smoothed), 2)

    # Plot 2x2 grid (zoom 0–4 s for first 3 panels to show PQRST morphology clearly)
    zoom = t <= 4.0
    fig, axes = plt.subplots(2, 2, figsize=(14.5, 8.8))
    ax_raw, ax_filt, ax_norm, ax_win = axes.flat

    ax_raw.plot(t[zoom], raw[zoom], color=ORANGE, alpha=0.82, linewidth=0.85, label="Raw (drift + 50 Hz + EMG)")
    ax_raw.plot(t[zoom], clean_ref[zoom], color="#1A1F26", linestyle="--", linewidth=1.0, alpha=0.85, label="Clean PQRST ref")
    ax_raw.set_xlabel("Time (s)")
    ax_raw.set_ylabel("Amplitude (mV)")
    ax_raw.set_title(f"1. Raw Noisy ECG Signal (250 Hz, zoomed 0–4 s)\nAC SNR: {snr_raw_ac_db:.2f} dB (mV raw: {snr_raw_mv_db:.2f} dB)")
    ax_raw.legend(loc="upper right", fontsize=8.0, frameon=True, facecolor="white", edgecolor="#CFD6DF")

    ax_filt.plot(t[zoom], filt_ac[zoom], color=BLUE, linewidth=1.0, label="Bandpass (0.5–40 Hz) + 50 Hz Notch")
    ax_filt.plot(t[zoom], clean_ac[zoom], color="#1A1F26", linestyle="--", linewidth=0.95, alpha=0.75, label="Clean PQRST ref (zero-mean)")
    ax_filt.set_xlabel("Time (s)")
    ax_filt.set_ylabel("Amplitude (mV, AC)")
    ax_filt.set_title(
        f"2. Filtered ECG Signal (Drift & Hum Removed)\n"
        f"AC SNR: {snr_filt_ac_db:.2f} dB (+{snr_filt_ac_db - snr_raw_ac_db:.2f} dB vs raw AC)"
    )
    ax_filt.legend(loc="upper right", fontsize=8.0, frameon=True, facecolor="white", edgecolor="#CFD6DF")

    ax_norm.plot(t[zoom], z_sig[zoom], color="#9AA5B1", alpha=0.7, linewidth=0.85, label="Z-score normalized")
    ax_norm.plot(t[zoom], smoothed[zoom], color=GREEN, linewidth=1.25, label=f"Moving avg smoothed (k={ma_window})")
    ax_norm.axhline(0.0, color="#6C757D", linestyle=":", linewidth=0.8)
    ax_norm.set_xlabel("Time (s)")
    ax_norm.set_ylabel("Normalized Amplitude (z)")
    ax_norm.set_title(
        f"3. Z-Score Normalized & Smoothed (μ={0.0 if abs(float(np.mean(z_sig))) < 1e-12 else float(np.mean(z_sig)):.2f}, σ={np.std(z_sig):.2f})\n"
        f"Z-scale SNR: {snr_filt_z_db:.2f} → {snr_smooth_z_db:.2f} dB (+{snr_smooth_z_db - snr_filt_z_db:.2f} dB)"
    )
    ax_norm.legend(loc="upper right", fontsize=8.0, frameon=True, facecolor="white", edgecolor="#CFD6DF")

    # Show first 3 overlapping windows vertically offset
    t_win = np.arange(win_len) / fs
    win_colors = [BLUE, ORANGE, GREEN]
    offsets = [7.0, 0.0, -7.0]
    for i in range(min(3, len(windows))):
        start_s = (i * step) / fs
        end_s = start_s + win_len / fs
        ax_win.plot(
            t_win,
            windows[i] + offsets[i],
            color=win_colors[i],
            linewidth=1.1,
            label=f"Window {i + 1}: [{start_s:.1f}–{end_s:.1f} s]",
        )
    ax_win.set_yticks(offsets)
    ax_win.set_yticklabels(["Win 1\n(0–2 s)", "Win 2\n(1–3 s)", "Win 3\n(2–4 s)"], fontweight="bold")
    ax_win.set_xlabel("Time within Window (s)")
    ax_win.set_title(
        f"4. Fixed-Length Windows (2.0 s = {win_len} pts, 50% overlap)\n"
        f"Total tensor shape: {windows.shape[0]} windows × {windows.shape[1]} samples"
    )
    ax_win.legend(loc="upper right", fontsize=8.0, frameon=True, facecolor="white", edgecolor="#CFD6DF")

    fig.suptitle(
        "Module 2 — ECG Signal Preprocessing Pipeline (Filter, Normalize, Smooth & Window)",
        fontsize=14.0,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=[0, 0.01, 1, 0.94], h_pad=2.5, w_pad=2.0)
    out_png = OUTPUTS_DIR / "m2_ecg_preprocessing.png"
    fig.savefig(out_png, dpi=DPI)
    plt.close(fig)

    return {
        "source": SAMPLE_ECG_PATH.relative_to(PROJECT_ROOT).as_posix(),
        "sample_rate_hz": int(fs),
        "duration_s": round(duration_s, 2),
        "samples": int(len(raw)),
        "filters": {"bandpass_hz": [0.5, 40.0], "butter_order": 4, "notch_hz": 50.0, "notch_q": 30.0},
        "zscore_mean": 0.0 if abs(float(np.mean(z_sig))) < 1e-12 else round(float(np.mean(z_sig)), 6),
        "zscore_std": round(float(np.std(z_sig)), 6),
        "moving_average_samples": ma_window,
        "windowing": {
            "window_duration_s": 2.0,
            "window_samples": win_len,
            "overlap_pct": 50,
            "step_samples": step,
            "window_count": int(windows.shape[0]),
            "tensor_shape": [int(windows.shape[0]), int(windows.shape[1])],
        },
        "snr_raw_db": snr_raw_ac_db,
        "snr_raw_mv_uncentered_db": snr_raw_mv_db,
        "snr_after_filter_db": snr_filt_ac_db,
        "snr_gain_filter_db": round(snr_filt_ac_db - snr_raw_ac_db, 2),
        "snr_before_smooth_z_db": snr_filt_z_db,
        "snr_after_smooth_z_db": snr_smooth_z_db,
        "snr_gain_smooth_z_db": round(snr_smooth_z_db - snr_filt_z_db, 2),
        "snr_note": (
            "DC offset is removed before comparing raw vs filtered ECG because a 0.5 Hz "
            f"high-pass stage intentionally removes baseline/DC ({float(np.mean(clean_ref)):+.3f} mV in clean_ecg_mv)."
        ),
        "output_png": out_png.relative_to(PROJECT_ROOT).as_posix(),
    }


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    configure_style()
    ensure_dirs()

    text_stats = run_text_modality()
    image_stats = run_image_modality()
    audio_stats = run_audio_modality()
    ecg_stats = run_ecg_modality()

    summary = {
        "module": "Module 2 — Preprocessing Data for All Modalities",
        "data_provenance_note": (
            "Text uses real social media tweets from data/splits/train.csv. "
            "Image, Audio, and ECG use deterministic offline synthetic benchmark assets "
            "in data/samples/ so the entire module runs 100% offline with measurable reference SNR/PSNR."
        ),
        "text": text_stats,
        "image": image_stats,
        "audio": audio_stats,
        "ecg": ecg_stats,
    }
    summary_path = OUTPUTS_DIR / "m2_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print(
        f"[module2] Text : corpus TF-IDF {text_stats['corpus_tfidf_shape']}, "
        f"sparsity={text_stats['corpus_tfidf_sparsity_pct']}%"
    )
    print(
        f"[module2] Image: noisy PSNR={image_stats['noisy_vs_clean']['psnr_db']} dB -> "
        f"Gaussian={image_stats['gaussian_filter']['psnr_db']} dB, "
        f"Median={image_stats['median_filter']['psnr_db']} dB"
    )
    print(
        f"[module2] Audio: {audio_stats['original_sample_rate_hz']} Hz stereo -> "
        f"{audio_stats['resampled_rate_hz']} Hz mono, trimmed -{audio_stats['trim_reduction_pct']}%, "
        f"SNR {audio_stats['silence_floor_snr_before_db']} -> {audio_stats['silence_floor_snr_after_db']} dB, "
        f"Mel={audio_stats['mel_spectrogram_shape']}, MFCC={audio_stats['mfcc_shape']}"
    )
    print(
        f"[module2] ECG  : SNR {ecg_stats['snr_raw_db']} -> {ecg_stats['snr_after_filter_db']} dB "
        f"(+{ecg_stats['snr_gain_filter_db']} dB), windows={ecg_stats['windowing']['tensor_shape']}"
    )
    for rel in (
        text_stats["output_json"],
        image_stats["output_png"],
        audio_stats["output_png"],
        ecg_stats["output_png"],
        summary_path.relative_to(PROJECT_ROOT).as_posix(),
    ):
        p = PROJECT_ROOT / rel
        print(f"[module2] Wrote {rel} ({p.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
