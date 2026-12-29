"""Phase 8 — Sequential End-to-End Pipeline Runner (Modules 1–6).

Executes the full offline analytical pipeline in order using the active Python
interpreter (`sys.executable`), printing wall-clock timing per stage, asserting
exit code 0, and verifying all expected output artifacts exist and are non-empty:

  1. Phase 1 (conditional): src/download_data.py  (only if raw data/splits/samples missing)
  2. Module 1 (EDA)       : src/module1_eda.py
  3. Module 2 (4 Mods)    : src/module2_all_modalities.py
  4. Module 3 (Training)  : src/module3_train.py
  5. Module 4 (Eval)      : src/module4_eval.py
  6. Module 5 (Benchmark) : src/benchmark_inference.py
  7. Module 6 (AI Tests)  : src/module6_experiments.py

Run from elc_sentiment_project/:
  python src/run_all.py
"""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path
from typing import List, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    FALLBACK_DATA_PATH,
    METADATA_PATH,
    MODEL_META_PATH,
    MODEL_PATH,
    OUTPUTS_DIR,
    RAW_DATA_PATH,
    SAMPLE_AUDIO_PATH,
    SAMPLE_ECG_PATH,
    SAMPLE_IMAGE_PATH,
    SAMPLE_IMAGE_REF_PATH,
    TEST_PATH,
    TRAIN_PATH,
    VAL_PATH,
)

EXPECTED_ARTIFACTS: Tuple[Path, ...] = (
    METADATA_PATH,
    TRAIN_PATH,
    VAL_PATH,
    TEST_PATH,
    SAMPLE_IMAGE_PATH,
    SAMPLE_IMAGE_REF_PATH,
    SAMPLE_AUDIO_PATH,
    SAMPLE_ECG_PATH,
    MODEL_PATH,
    MODEL_META_PATH,
    OUTPUTS_DIR / "m1_dataset_summary.json",
    OUTPUTS_DIR / "m1_eda_summary.json",
    OUTPUTS_DIR / "m1_class_dist.png",
    OUTPUTS_DIR / "m1_word_freq.png",
    OUTPUTS_DIR / "m1_stopwords.png",
    OUTPUTS_DIR / "m1_length_dist.png",
    OUTPUTS_DIR / "m2_text_demo.json",
    OUTPUTS_DIR / "m2_summary.json",
    OUTPUTS_DIR / "m2_image_preprocessing.png",
    OUTPUTS_DIR / "m2_audio_preprocessing.png",
    OUTPUTS_DIR / "m2_ecg_preprocessing.png",
    OUTPUTS_DIR / "m3_model_comparison.json",
    OUTPUTS_DIR / "m4_metrics.json",
    OUTPUTS_DIR / "m4_confusion_matrix.png",
    OUTPUTS_DIR / "m4_learning_curve.png",
    OUTPUTS_DIR / "m4_unseen_samples.csv",
    OUTPUTS_DIR / "m5_latency_benchmark.json",
    OUTPUTS_DIR / "m6_exp1_unexpected.csv",
    OUTPUTS_DIR / "m6_exp2_realworld.csv",
    OUTPUTS_DIR / "m6_exp3_perturbations.csv",
    OUTPUTS_DIR / "m6_perturbation_shifts.png",
    OUTPUTS_DIR / "m6_summary.json",
)


def _needs_phase1() -> bool:
    has_raw = any(
        p.exists() and p.stat().st_size > 100_000
        for p in (RAW_DATA_PATH, FALLBACK_DATA_PATH)
    )
    required_local = (
        METADATA_PATH,
        TRAIN_PATH,
        VAL_PATH,
        TEST_PATH,
        SAMPLE_IMAGE_PATH,
        SAMPLE_IMAGE_REF_PATH,
        SAMPLE_AUDIO_PATH,
        SAMPLE_ECG_PATH,
    )
    return (not has_raw) or any(not p.exists() or p.stat().st_size == 0 for p in required_local)


def _run_stage(label: str, script_rel: str, warn_flags: List[str]) -> float:
    script_path = PROJECT_ROOT / script_rel
    if not script_path.exists():
        raise FileNotFoundError(f"Missing stage script: {script_path}")

    cmd = [sys.executable, *warn_flags, str(script_path)]
    print(f"\n[run_all] === {label} ({script_rel}) ===", flush=True)
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, cwd=str(PROJECT_ROOT), check=False)
    elapsed_s = time.perf_counter() - t0
    if proc.returncode != 0:
        raise RuntimeError(
            f"[run_all] Stage '{label}' ({script_rel}) failed with exit code {proc.returncode} "
            f"after {elapsed_s:.2f}s."
        )
    print(f"[run_all] OK — {label} finished in {elapsed_s:.2f}s", flush=True)
    return elapsed_s


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    # Preserve caller warning options (e.g., `-W error`) in subprocesses
    warn_flags: List[str] = []
    for opt in sys.warnoptions:
        warn_flags.extend(["-W", opt])

    stages: List[Tuple[str, str]] = []
    if _needs_phase1():
        stages.append(("Phase 1 — Data Prep & Splits", "src/download_data.py"))
    else:
        raw_name = RAW_DATA_PATH.name if RAW_DATA_PATH.exists() else FALLBACK_DATA_PATH.name
        print(
            f"[run_all] Skipping Phase 1 download (found local {raw_name}, splits, and samples).",
            flush=True,
        )

    stages.extend(
        [
            ("Module 1 — EDA", "src/module1_eda.py"),
            ("Module 2 — All 4 Modalities", "src/module2_all_modalities.py"),
            ("Module 3 — Feature Extraction & Training", "src/module3_train.py"),
            ("Module 4 — Evaluation & Analysis", "src/module4_eval.py"),
            ("Module 5 — Latency Benchmark", "src/benchmark_inference.py"),
            ("Module 6 — AI Exploration Experiments", "src/module6_experiments.py"),
        ]
    )

    total_t0 = time.perf_counter()
    timings: List[Tuple[str, float]] = []
    for label, script_rel in stages:
        elapsed = _run_stage(label, script_rel, warn_flags)
        timings.append((label, elapsed))

    missing_or_empty = [
        p.relative_to(PROJECT_ROOT).as_posix()
        for p in EXPECTED_ARTIFACTS
        if not p.exists() or p.stat().st_size == 0
    ]
    if missing_or_empty:
        raise RuntimeError(
            "[run_all] Missing or empty expected artifacts:\n  - "
            + "\n  - ".join(missing_or_empty)
        )

    total_s = time.perf_counter() - total_t0
    print("\n[run_all] === Timing Summary ===", flush=True)
    for label, elapsed in timings:
        print(f"[run_all]   {label:42s}: {elapsed:6.2f}s", flush=True)
    print(f"[run_all]   {'Total wall time':42s}: {total_s:6.2f}s", flush=True)
    print(
        f"[run_all] Verified all {len(EXPECTED_ARTIFACTS)} expected data/model/output artifacts exist and are non-empty.",
        flush=True,
    )
    print("[run_all] Launch live dashboard with: streamlit run app.py", flush=True)


if __name__ == "__main__":
    main()
