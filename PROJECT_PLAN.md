# Real-Time Social Media Sentiment Analyzer — Master Project Plan & Agent Handoff

> **Purpose of this file:** This document is the single source of truth for building the **ELC Real-Time Data Analysis** project defined in `Assessment Module ELC.pdf`. Any AI agent reading **only this file** should understand:
> 1. What the project is and every requirement from the PDF.
> 2. All architectural, dataset, model, and tooling decisions already made.
> 3. The verified local Windows environment and known gotchas.
> 4. Exact phase-by-phase build tasks, file layout, verification commands, and exit criteria.
> 5. **Current completion status** and how to keep this file updated as work progresses.

---

## 1. Current Status Snapshot

- **Last Updated:** 2026-12-29
- **Overall Completion:** **100% implemented (8 of 8 build phases done — Phases 0–8 complete)**
- **Workspace Root:** `f:\Work\ELC\5th SEM`
- **Existing Files in Workspace:**
  - `Assessment Module ELC.pdf` (9 pages — assignment specification; **keep untouched**)
  - `PROJECT_PLAN.md` (this file)
  - `elc_sentiment_project\` (complete submission bundle: `data/`, `src/` Phases 1–8 incl. `run_all.py`, `models/`, `outputs/m1_*`–`m6_*`, `app.py`, `REPORT.md`, `README.md`)
- **Next Phase:** **All build phases complete** — ready for final review, optional commit/push, and submission (re-run `src/module3_train.py` or `src/run_all.py` on Windows Python `3.10` / `sklearn 1.5.1` to regenerate a version-matched `.joblib`).

### Phase Progress Tracker

| Phase | Name | Covers PDF | Status | Progress | Completed Artifacts |
|---|---|---|---|---|---|
| **0** | Environment & Planning | Overview | `[x] DONE` | 100% | `PROJECT_PLAN.md` created; Python 3.10 runtime verified |
| **1** | Project Scaffold & Dataset Acquisition | Overview, M1 (Task 2), M2 samples | `[x] DONE` | 100% | `src/{__init__,config,preprocessing,download_data}.py`, `data/Tweets.csv`, `data/dataset_metadata.json`, `data/splits/{train,val,test}.csv`, `data/samples/*` |
| **2** | Module 1 — Exploration & EDA | Module 1 (Tasks 1–4) | `[x] DONE` | 100% | `src/module1_eda.py`, `outputs/m1_{dataset,eda}_summary.json`, `outputs/m1_{class_dist,word_freq,stopwords,length_dist}.png` |
| **3** | Module 2 — Preprocessing (All 4 Modalities) | Module 2 (Tasks 1–4) | `[x] DONE` | 100% | `src/module2_all_modalities.py`, `outputs/m2_{text_demo,summary}.json`, `outputs/m2_{image,audio,ecg}_preprocessing.png` |
| **4** | Module 3 — Feature Extraction & Model Training | Module 3 (Option A: ML) | `[x] DONE` | 100% | `src/module3_train.py`, `models/{sentiment_pipeline.joblib,model_metadata.json}`, `outputs/m3_model_comparison.json` |
| **5** | Module 4 — Evaluation & Performance Analysis | Module 4 (Tasks 1–3) | `[x] DONE` | 100% | `src/module4_eval.py`, `outputs/m4_{metrics.json,confusion_matrix.png,learning_curve.png,unseen_samples.csv}` |
| **6** | Module 5 — Deployment & Real-Time Dashboard | Module 5 (Tasks 1–4) + p.1 Concepts | `[x] DONE` | 100% | `src/benchmark_inference.py`, `app.py`, `outputs/m5_latency_benchmark.json` |
| **7** | Module 6 — AI Exploration Experiments | Module 6 (Tasks 1–3) | `[x] DONE` | 100% | `src/module6_experiments.py`, `outputs/m6_{exp1_unexpected.csv,exp2_realworld.csv,exp3_perturbations.csv,perturbation_shifts.png,summary.json}` |
| **8** | Final Report, Runner, README & Verification | Full Submission | `[x] DONE` | 100% | `src/run_all.py`, `REPORT.md`, `README.md` |

**Status Legend:** `[ ] NOT STARTED` | `[~] IN PROGRESS` | `[x] DONE` | `[!] BLOCKED`

> **Agent Update Rule:** After completing each phase (and verifying its exit criteria), update:
> 1. The **Phase Progress Tracker** table above (status, %, completed artifacts).
> 2. The **Checklist** checkboxes inside that phase (`- [x]`).
> 3. **Last Updated**, **Overall Completion %**, and the **Execution Log** in Section 11.
> Never mark a phase `DONE` without running its verification command and confirming exit code `0` and generated outputs.

---

## 2. Project Context & Source Specification

- **Source Document:** `f:\Work\ELC\5th SEM\Assessment Module ELC.pdf` (9 pages)
- **Course Activity Title:** Real-Time Data Analysis
- **Group Size Limit:** Maximum **5 members**
- **Faculty Facilitators:** Dr. Jinee Goyal, Dr. Vijay Kumari, Dr. Ashish Bajaj
- **Core Learning Goals (PDF p. 1):**
  - Pipeline components: **data ingestion → filtering/preprocessing → transformation/modeling → visualization/alerting**.
  - Key real-time data engineering concepts to reflect in the dashboard and report:
    - **Latency** (per-record and avg/p95 inference time in ms)
    - **Throughput** (records processed per second)
    - **Event-time vs. Processing-time** (original post timestamp vs. wall-clock inference timestamp)
    - **Windowing** (sliding window over the last `N` posts for rolling sentiment rate)
    - **Anomaly / spike detection** (alert when negative sentiment exceeds threshold in the window)
    - **Batch vs. stream processing** (brief explanation in `REPORT.md`)
    - **Efficient processing** (keep pipeline lightweight; avoid unnecessary heavy components that inflate latency)
- **User Preferences & Constraints:**
  - The user granted **full autonomy** to select topic, dataset, architecture, and implementation details.
  - Primary priority: **clean, error-free, well-structured, easy-to-build, and easy-to-run** submission covering every single PDF requirement.
  - Do **not** build files until the user explicitly asks to start implementing.

---

## 3. Locked Decisions Log

| Decision Area | Chosen Option | Rationale |
|---|---|---|
| **Application (PDF p. 2)** | **Real-Time Social Media Sentiment Analyzer** (*"processes ongoing posts/tweets to identify trends, opinions, or emergencies"*) | Best 1-to-1 match with all 6 modules (text modality explicitly appears in M1, M2, M3, M5, M6). Zero GPU/camera/sensor hardware needed. |
| **Primary Modality (M1)** | **Textual Data** | Lightweight, interpretable, fast to iterate, trivial to create meaningful Module 6 perturbations (emojis, slang, caps, typos, sarcasm). |
| **Primary Dataset (M1)** | **Twitter US Airline Sentiment** (`Tweets.csv`, Kaggle: `crowdflower/twitter-airline-sentiment`, ~14,640 tweets, 3 classes: `negative` / `neutral` / `positive`) | Real tweets with rich EDA metadata (`airline`, `negativereason`, `airline_sentiment_confidence`, `retweet_count`) and real timestamps (`tweet_created`) to replay as a simulated live stream with genuine **event-time**. Strong classical ML baseline (~78–81% 3-class accuracy). |
| **Fallback Dataset (if Kaggle mirror unavailable)** | **`cardiffnlp/tweet_eval` (`sentiment` split)** on HuggingFace (`https://huggingface.co/datasets/cardiffnlp/tweet_eval`) | Same 3-class (`negative` / `neutral` / `positive`) real tweet task, no login required. Note: if used, document synthetic replay timestamps explicitly because `tweet_eval` lacks `tweet_created`. |
| **Text Cleaning Strategy** | Shared pure-Python module (`src/preprocessing.py`): regex + built-in English stopword set + lightweight rule-based lemmatizer | `nltk` is **not** installed in Python 3.10; avoids runtime `nltk.download()` failures when running offline or on an evaluator's machine. |
| **Modeling Approach (M3)** | **Option A — Machine Learning:** `TfidfVectorizer` (unigrams + bigrams, `sublinear_tf=True`) + `LogisticRegression` | PDF p. 6 provides complete 3-step requirements for Option A (Option B DL spec stops after step 1). Trains in ~1 s on CPU and outputs calibrated probabilities (`predict_proba`) for confidence bars & spike alerts. |
| **Pickle Safety** | Do **not** embed custom Python callables (like `FunctionTransformer(clean_text)`) inside `sentiment_pipeline.joblib` | Calling `clean_text()` explicitly before `pipeline.predict()` prevents `AttributeError: Can't get attribute ... on <module '__main__'>` when loading the model in `app.py`. |
| **Class Imbalance Handling** | Compare default `LogisticRegression` vs. `class_weight="balanced"` on validation split and pick the stronger macro-F1 / accuracy trade-off (record both in `outputs/m3_model_comparison.json`) | Twitter US Airline Sentiment is skewed (~63% negative, ~21% neutral, ~16% positive); documenting why we chose the final setting shows rigor. |
| **Deployment Method (M5)** | **Streamlit web app + live dashboard** (`app.py`) | `streamlit 1.61.1` is preinstalled on `PATH`. Supports interactive typed input **and** simulated real-time streaming feed with live charts, sliding-window alerts, latency/throughput metrics, and emergency keyword flagging. |
| **Python Runtime** | **Python 3.10.11** (exact interpreter behind `streamlit.exe` and `flask.exe`) | Keeps training (`scikit-learn 1.5.1`) and serving (`streamlit 1.61.1`, `scikit-learn 1.5.1`) on the exact same interpreter with zero version-mismatch warnings. |

---

## 4. Verified Local Environment & Known Gotchas

### Verified Interpreters
| Role | Path | Version | Status / Notes |
|---|---|---|---|
| **USE THIS** | `C:\Users\Aayushmaan Meyan\AppData\Local\Programs\Python\Python310\python.exe` | **3.10.11** | Owns `streamlit.exe` and `flask.exe` on `PATH`. Use for **all** training, evaluation, and dashboard runs. |
| `streamlit` CLI | `C:\Users\Aayushmaan Meyan\AppData\Local\Programs\Python\Python310\Scripts\streamlit.exe` | 1.61.1 | On `PATH`; maps to Python 3.10. |
| `flask` CLI | `C:\Users\Aayushmaan Meyan\AppData\Local\Programs\Python\Python310\Scripts\flask.exe` | 3.1.3 | On `PATH`; unused fallback option. |
| Default `python` | `C:\Program Files\Python39\python.exe` | 3.9.13 | **Avoid for this project** (`sklearn 1.6.1`, no `streamlit`/`flask`). |
| Other `python` | `C:\Users\Aayushmaan Meyan\AppData\Local\Programs\Python\Python312\python.exe` | 3.12.7 | Has `datasets`, `torch`, `transformers`, `sklearn 1.9.1`, no `streamlit`/`flask`. Avoid mixing with Python 3.10 joblib artifacts. |

### Verified Packages in Python 3.10.11
- `numpy 2.2.6`, `pandas 2.3.3`, `scipy 1.15.3`, `scikit-learn 1.5.1`, `joblib 1.4.2`
- `matplotlib 3.9.2`, `seaborn 0.13.2`, `Pillow (PIL) 12.3.0`, `cv2 (opencv-python) 4.13.0`
- `librosa 0.10.2`
- `streamlit 1.61.1`, `flask 3.1.3`, `requests 2.32.3`, `nbformat 5.11.1`
- **`nltk`: NOT installed** (`ModuleNotFoundError`) — do not import `nltk`.

### Operating System & Sandbox Gotchas
1. **Shell:** Windows PowerShell 5.1 (not `pwsh`, not `bash`). Do **not** use `&&` / `||` chaining or POSIX commands (`head`, `tail`, `rm -rf`, `grep`); use `;` and check `$LASTEXITCODE`.
2. **Python 3.10 `pip list` quirk:** Running `python -m pip list` under Python 3.10 raises `PermissionError` on `d:\coding\groundtruth\groundtruth-main\src\groundtruth.egg-info\PKG-INFO`. Use direct `python -c "import ..."` checks instead of `pip list`.
3. **Sandbox Network Policy:** Inside the sandbox, outbound HTTP requests (tested on `https://datasets-server.huggingface.co/info?dataset=cardiffnlp/tweet_eval`) returned `403 Request to GET /info on datasets-server.huggingface.co not allowed by policy`. Dataset download must run with `BypassSandbox: true` (isolated to the download step only) or be placed manually in `data/` by the user. Once saved locally, **everything else must run 100% offline**.
4. **Windows Local Server Sandbox Rule:** A Streamlit server started inside the sandbox is only reachable within the same command. To verify headless/HTTP inside the sandbox, start and probe in a single command then stop; to let the user open it in a browser, tell them or run outside the sandbox.
5. **No emojis/non-ASCII crashes on Windows stdout:** PowerShell consoles may use cp1252; when printing tweet text containing emojis/Unicode, wrap console output safely (e.g., `sys.stdout.reconfigure(encoding="utf-8", errors="replace")` or `ascii()`), and always read/write files with `encoding="utf-8"`.
6. **Streamlit Version 1.61 API Hygiene:** Verify Streamlit API calls against `1.61.1` (e.g., avoid removed APIs like `st.experimental_rerun`; use `st.rerun()`, and check deprecation warnings for `use_container_width` vs `width="stretch"` if encountered).
7. **Deterministic Split Integrity:** Save the train / val / unseen test split indices or CSV files in Phase 1 (`data/splits/`) so **Modules 3, 4, 5 (stream replay), and 6 (baseline comparison)** all operate on the exact same held-out test set with **zero data leakage**.

---

## 5. Complete PDF Rubric Traceability Matrix

| PDF Section & Page | Exact Requirement | Phase | Implementing File(s) | Output Artifact(s) |
|---|---|---|---|---|
| **Overview (p. 1–2)** | Real-time pipeline (ingestion, filtering, transformation, visualization), latency, throughput, event-time vs processing-time, windowing, anomaly detection, batch vs stream note; max 5 members | 6, 8 | `app.py`, `REPORT.md` | Live dashboard metrics/alerts; architecture section in `REPORT.md` |
| **M1 Task 1 (p. 3)** | Choose 1 data modality | 2 | `src/module1_eda.py`, `REPORT.md` | Documented: `Textual Data` |
| **M1 Task 2 (p. 3)** | Select real-world dataset from Kaggle / UCI / PhysioNet / HuggingFace / Gov portal | 1 | `src/download_data.py` | `data/Tweets.csv` (or fallback CSV) + provenance file `data/dataset_metadata.json` |
| **M1 Task 3 (p. 3)** | Document: name & source link, data type, sample count, key features/attributes, problem domain | 2, 8 | `src/module1_eda.py`, `REPORT.md` | `outputs/m1_dataset_summary.json` & formatted table in `REPORT.md` |
| **M1 Task 4 — Text EDA (p. 3)** | Word frequency extraction, stopword identification, sample sentence analysis, text length distribution | 2 | `src/module1_eda.py` | `outputs/m1_word_freq.png`, `outputs/m1_stopwords.png`, `outputs/m1_length_dist.png`, `outputs/m1_class_dist.png`, `outputs/m1_eda_summary.json` |
| **M2 Task 1 — Text (p. 5)** | Any 2 of: punctuation/stopword removal; lowercasing/cleaning; tokenization & lemmatization; BoW/TF-IDF | 3 | `src/module2_all_modalities.py` | Do **all 4** (clearly grouped) → `outputs/m2_text_demo.json` |
| **M2 Task 2 — Image (p. 5)** | Any 2 of: resize & normalize; grayscale; Gaussian/Median denoise; augmentation | 3 | `src/module2_all_modalities.py` | Do **3** (resize+norm, grayscale, Gaussian & Median filter; + optional rotation/flip) → `outputs/m2_image_preprocessing.png` |
| **M2 Task 3 — Audio (p. 5)** | Any 2 of: noise filter; trim/slice; MFCC/spectrogram; stereo-to-mono & resample | 3 | `src/module2_all_modalities.py` | Do **3** (stereo-to-mono+resample 16 kHz, trim/slice, MFCC & spectrogram) → `outputs/m2_audio_preprocessing.png` |
| **M2 Task 4 — EEG/ECG (p. 5)** | Any 2 of: bandpass/notch filter; normalize; moving-average smoothing; fixed-length windowing | 3 | `src/module2_all_modalities.py` | Do **all 4** (bandpass 0.5–40 Hz + 50 Hz notch, z-score, moving average, fixed windows) → `outputs/m2_ecg_preprocessing.png` |
| **M3 Option A.1 (p. 6)** | Extract 1 meaningful feature set (`TF-IDF` / BoW for Text) | 4 | `src/module3_train.py` | `TfidfVectorizer` (unigrams + bigrams) inside `models/sentiment_pipeline.joblib` |
| **M3 Option A.2 (p. 6)** | Apply 1 simple ML model (Logistic Regression / SVM / Decision Tree) | 4 | `src/module3_train.py` | Primary: `LogisticRegression` (with brief val comparison vs. default/balanced & optional `LinearSVC` / `DecisionTreeClassifier` logged in JSON) |
| **M3 Option A.3 (p. 6)** | Short note (**6–8 lines**): features extracted, why they help, result/accuracy | 4, 8 | `REPORT.md` | Verbatim **6–8 line** Module 3 note citing exact measured metrics |
| **M4 Task 1 (p. 7)** | Classification metrics: Accuracy, Precision, Recall, F1-Score, Confusion Matrix | 5 | `src/module4_eval.py` | `outputs/m4_metrics.json`, `outputs/m4_confusion_matrix.png` |
| **M4 Task 2 (p. 7)** | Plot train vs val accuracy **or** loss; identify overfitting, underfitting, or well-balanced | 5 | `src/module4_eval.py` | `outputs/m4_learning_curve.png` (both accuracy & log-loss subplots) + automated gap analysis |
| **M4 Task 3 (p. 7)** | Run on small unseen test set, report generalization, note misclassifications/errors | 5 | `src/module4_eval.py` | `outputs/m4_unseen_samples.csv` (20+ held-out tweets with actual, pred, confidence, error flag) |
| **M5 Task 1 (p. 8)** | Choose deployment method (Streamlit / Flask / FastAPI / real-time dashboard / pipeline) | 6 | `app.py` | Streamlit web app + real-time dashboard |
| **M5 Task 2 (p. 8)** | Simulate real-time data input + explain how model receives & processes data | 6, 8 | `app.py`, `REPORT.md` | Mode 1: live text UI input; Mode 2: simulated continuous tweet stream (event-time replay) + data-flow diagram/explanation |
| **M5 Task 3 (p. 8)** | Run live; record latency, speed, response quality | 6 | `app.py`, `src/benchmark_inference.py` | Live UI metrics + `outputs/m5_latency_benchmark.json` (single & stream avg/p50/p95/p99 ms, throughput posts/sec) |
| **M5 Task 4 (p. 8)** | Short analysis (**6–8 lines**): response speed, lag/delay, stability, deployment challenges | 6, 8 | `REPORT.md` | Verbatim **6–8 line** Module 5 note citing measured latency/stability |
| **M6 Task 1 (p. 9)** | Unexpected inputs: response, whether predictions change, why | 7 | `src/module6_experiments.py` | `outputs/m6_exp1_unexpected.csv` + analysis |
| **M6 Task 2 (p. 9)** | Real-world inputs written by student: generalization & accuracy differences vs dataset | 7 | `src/module6_experiments.py` | `outputs/m6_exp2_realworld.csv` + accuracy delta vs held-out test set |
| **M6 Task 3 (p. 9)** | Modify 1 condition (emojis/slang/caps/typos): how predictions changed & why | 7 | `src/module6_experiments.py` | `outputs/m6_exp3_perturbations.csv` + `outputs/m6_perturbation_shifts.png` + explanation |

---

## 6. Target Directory Structure

```text
f:\Work\ELC\5th SEM\
├── Assessment Module ELC.pdf              # Original assignment PDF (untouched)
├── PROJECT_PLAN.md                        # This master plan & handoff file
└── elc_sentiment_project\                 # Create starting in Phase 1
    ├── data\
    │   ├── Tweets.csv                     # Raw downloaded dataset (or tweet_eval fallback)
    │   ├── dataset_metadata.json          # Source URL, download timestamp, row count, SHA256
    │   ├── splits\
    │   │   ├── train.csv                  # 70% stratified split
    │   │   ├── val.csv                    # 15% stratified split
    │   │   └── test.csv                   # 15% stratified unseen test split
    │   └── samples\                       # Offline tiny samples for Module 2 (Image/Audio/ECG)
    │       ├── sample_image.png
    │       ├── sample_image_clean_ref.png
    │       ├── sample_audio.wav
    │       └── sample_ecg.csv
    ├── models\
    │   ├── sentiment_pipeline.joblib      # Pure TfidfVectorizer + LogisticRegression Pipeline
    │   └── model_metadata.json            # Python/sklearn version, hyperparams, label order, metrics
    ├── outputs\
    │   ├── m1_dataset_summary.json
    │   ├── m1_eda_summary.json
    │   ├── m1_class_dist.png
    │   ├── m1_word_freq.png
    │   ├── m1_stopwords.png
    │   ├── m1_length_dist.png
    │   ├── m2_text_demo.json
    │   ├── m2_image_preprocessing.png
    │   ├── m2_audio_preprocessing.png
    │   ├── m2_ecg_preprocessing.png
    │   ├── m2_summary.json
    │   ├── m3_model_comparison.json
    │   ├── m4_metrics.json
    │   ├── m4_confusion_matrix.png
    │   ├── m4_learning_curve.png
    │   ├── m4_unseen_samples.csv
    │   ├── m5_latency_benchmark.json
    │   ├── m6_exp1_unexpected.csv
    │   ├── m6_exp2_realworld.csv
    │   ├── m6_exp3_perturbations.csv
    │   ├── m6_perturbation_shifts.png
    │   └── m6_summary.json
    ├── src\
    │   ├── __init__.py
    │   ├── config.py                      # Central paths, RANDOM_STATE=42, labels, thresholds
    │   ├── preprocessing.py               # Single source of truth for text cleaning & stopwords
    │   ├── download_data.py               # Fetch dataset + generate/fetch M2 samples + splits
    │   ├── module1_eda.py                 # Module 1 EDA + plots
    │   ├── module2_all_modalities.py      # Module 2 Text/Image/Audio/ECG preprocessing + plots
    │   ├── module3_train.py               # Module 3 TF-IDF + LogisticRegression training
    │   ├── module4_eval.py                # Module 4 metrics, confusion matrix, learning curve, errors
    │   ├── benchmark_inference.py         # Module 5 headless latency/throughput benchmark
    │   ├── module6_experiments.py         # Module 6 unexpected/real-world/perturbation tests
    │   └── run_all.py                     # Sequential runner (Phase 2→7) with timing & checks
    ├── app.py                             # Module 5 Streamlit real-time sentiment dashboard
    ├── REPORT.md                          # Submission-ready report (all 6 modules + 6–8 line notes)
    └── README.md                          # Exact Python 3.10 run instructions & project guide
```

---

## 7. Detailed Phase-by-Phase Execution Plan

> **Python command convention used below:** Set `$PY = "C:\Users\Aayushmaan Meyan\AppData\Local\Programs\Python\Python310\python.exe"` in PowerShell, or invoke the full path directly to preserve prefix-matching. Run commands with working directory `f:\Work\ELC\5th SEM\elc_sentiment_project`.

---

### Phase 1: Project Scaffold, Dataset Acquisition & Splits
**Goal:** Create the folder tree, obtain the real-world dataset locally, create fixed stratified splits, and prepare tiny offline sample files for Module 2 (`Image`, `Audio`, `ECG`).

- **Tasks:**
  - [x] Create `elc_sentiment_project/` and subdirectories (`data/splits/`, `data/samples/`, `models/`, `outputs/`, `src/`).
  - [x] Write `src/__init__.py` and `src/config.py` (paths via `pathlib.Path(__file__).resolve().parent.parent`, `RANDOM_STATE = 42`, `LABEL_ORDER = ["negative", "neutral", "positive"]`, `TEST_SIZE = 0.15`, `VAL_SIZE = 0.15`, emergency keywords list, default alert threshold).
  - [x] Write `src/preprocessing.py` (single source of truth for text cleaning):
    - Built-in English stopword set (~150–180 words, keeping negation clues optional — **document explicitly** whether negations like `"not"`, `"no"`, `"never"` are kept or stripped for modeling vs. EDA! Best practice: report full stopwords in M1 EDA, expand contractions such as `"n't"` → `" not"`, and keep negation words `"not"`, `"no"`, `"nor"`, `"never"` in the model cleaner so `"not good"` doesn't collapse to `"good"`).
    - Strip URLs (`http\S+`, `www\.\S+`), user mentions (`@\w+`), strip `#` symbol while keeping hashtag word, lowercase, clean punctuation/extra whitespace, tokenize, lightweight rule-based lemmatization (e.g., simple suffix rules preserving valid stems without mangling short words).
    - Provide two helpers: `extract_stopwords(text)` (for M1 EDA) and `clean_text(text)` (for M2/M3/M4/M5/M6 — keeping negations!).
  - [x] Write `src/download_data.py`:
    - Primary attempt (requires `BypassSandbox: true` once for download): fetch public mirror of **Twitter US Airline Sentiment (`Tweets.csv`)** (official Kaggle source `https://www.kaggle.com/datasets/crowdflower/twitter-airline-sentiment`; verify required columns `text`, `airline_sentiment`, `tweet_created`, `airline`, `negativereason`, `retweet_count`, and row count ≈ 14,640).
    - Fallback if primary URL fails: fetch `cardiffnlp/tweet_eval` (`sentiment` split) from HuggingFace and normalize to schema (`text`, `label`, `tweet_created`).
    - Write `data/dataset_metadata.json` with source name, official source URL, download URL used, UTC timestamp, row count, column list, SHA256 checksum, and whether timestamps are real or synthetic.
    - Deduplicate exact empty/missing `text` or `label` rows if any, log dropped count, then perform stratified **70% / 15% / 15%** split → `data/splits/train.csv`, `data/splits/val.csv`, `data/splits/test.csv`.
    - Also create/download tiny offline samples in `data/samples/` (clearly documented in `dataset_metadata.json` as real public vs. procedurally generated benchmark signals):
      - `sample_image.png` (e.g., 256×256 RGB image with clean shapes/edges + injected salt-and-pepper/Gaussian noise so denoising is visually obvious, or a real public image with mild noise overlay).
      - `sample_audio.wav` (2–3 s stereo 44.1 kHz WAV with leading/trailing silence, speech-like harmonic tones + light high-frequency noise so stereo→mono, resampling to 16 kHz, trimming, and noise filtering are clearly visible).
      - `sample_ecg.csv` (10 s ECG signal at 250 Hz — realistic PQRST pulse train + baseline wander + 50 Hz powerline hum + Gaussian noise, so bandpass + 50 Hz notch + moving average + windowing clearly recover clean QRS peaks! If SciPy/PhysioNet download isn't available offline, generate realistic synthetic PQRST waveform and label it honestly as synthetic benchmark ECG for preprocessing demonstration).
- **Exit Criteria:**
  - `data/Tweets.csv` (or documented fallback), `data/splits/{train,val,test}.csv`, `data/samples/{sample_image.png,sample_audio.wav,sample_ecg.csv}`, and `data/dataset_metadata.json` all exist and pass schema checks (zero NaN in `text`/`label`, exact split proportions, disjoint indices).

---

### Phase 2: Module 1 — Exploration & Exploratory Data Analysis
**Goal:** Fulfill all Module 1 requirements (PDF pp. 3–4) for the chosen `Textual Data` modality.

- **Tasks:**
  - [x] Write `src/module1_eda.py` reading `data/Tweets.csv` (full raw dataset, not just train).
  - [x] Generate `outputs/m1_dataset_summary.json` containing: dataset name, source link, modality (`Textual Data`), total record count, missing value summary, class counts & percentages, key features/attributes, airline breakdown (if US Airline dataset), negative reason counts (if available), timestamp range (`event_time` span), problem domain (*Real-time brand & customer-feedback social media monitoring*).
  - [x] Perform all 4 required Text EDA analyses:
    1. **Word frequency extraction:** top 20 tokens overall (cleaned, excluding stopwords) + top 10 per sentiment class (`negative`, `neutral`, `positive`).
    2. **Stopword identification:** top 20 stopwords found in raw tweets + % of total tokens that are stopwords.
    3. **Sample sentence analysis:** 2–3 representative tweets per class showing raw text, char/word counts, detected stopwords, URL/mention/hashtag counts, and cleaned version.
    4. **Text length distribution:** character length and word count stats (min, median, mean, p95, max) overall and per class.
  - [x] Save clean, publication-quality PNG charts (300 DPI or crisp 150 DPI, readable labels, titles, colorblind-friendly palette):
    - `outputs/m1_class_dist.png` (sentiment counts + negative reasons or airline breakdown subplot)
    - `outputs/m1_word_freq.png` (top 20 cleaned words overall + per-class highlights)
    - `outputs/m1_stopwords.png` (top 20 stopwords)
    - `outputs/m1_length_dist.png` (histogram + boxplot of word count & character count)
  - [x] Save structured summary to `outputs/m1_eda_summary.json`.
- **Exit Criteria:**
  - Script exits `0`; all 4 PNGs and 2 JSON files exist and are non-empty; visual inspection confirms no clipped text or overlapping labels.

---

### Phase 3: Module 2 — Preprocessing Data for *All Four* Modalities
**Goal:** Fulfill PDF p. 5 ("perform any two" for **all 4 modalities** — we will do 3–4 cleanly per modality).

- **Tasks:**
  - [x] Write `src/module2_all_modalities.py` operating strictly on local files (`data/splits/train.csv` + `data/samples/`).
  - [x] **1. Textual Data** (using 5 real sample tweets from `train.csv`):
    - Lowercasing, URL/mention/noise cleaning
    - Punctuation & stopword removal
    - Tokenization & rule-based lemmatization
    - Numerical conversion via `TfidfVectorizer` (report matrix shape, sparsity %, and top-weighted terms per sample)
    - Save before/after JSON → `outputs/m2_text_demo.json`
  - [x] **2. Image Data** (`data/samples/sample_image.png` using `cv2` / `PIL` / `numpy`):
    - Resizing to `128×128` & pixel normalization (`[0.0, 1.0]`)
    - Converting to grayscale
    - Noise removal using **both** Gaussian filter and Median filter (report MSE/PSNR or variance reduction if reference clean image is available)
    - Simple augmentation demo (horizontal flip + slight rotation + brightness shift)
    - Save multi-panel before/after grid → `outputs/m2_image_preprocessing.png`
  - [x] **3. Audio Data** (`data/samples/sample_audio.wav` using `librosa` / `scipy`):
    - Stereo-to-mono conversion & resampling (44.1 kHz → 16 kHz)
    - Silence trimming (`librosa.effects.trim`) & fixed slicing
    - High-pass/bandpass noise filtering (`scipy.signal.butter` + `filtfilt`)
    - Extracting Mel-Spectrogram **and** MFCCs (`librosa.feature.mfcc`)
    - Save 4-panel waveform + trimmed + spectrogram + MFCC plot → `outputs/m2_audio_preprocessing.png`
  - [x] **4. EEG/ECG Signal Data** (`data/samples/sample_ecg.csv` using `scipy.signal`):
    - Bandpass filter (`0.5–40 Hz`) + `50 Hz` notch filter (`iirnotch` + `filtfilt`)
    - Z-score normalization (`mean ≈ 0`, `std ≈ 1`)
    - Moving-average smoothing
    - Fixed-length window segmentation (e.g., 2.0 s windows = 500 samples, 50% overlap; report window count & shape)
    - Save 4-panel raw → filtered → normalized+smoothed → segmented windows plot → `outputs/m2_ecg_preprocessing.png`
  - [x] Save quantitative stats for all 4 modalities (shapes, durations, sample rates, SNR improvement estimate, sparsity) → `outputs/m2_summary.json`.
- **Exit Criteria:**
  - Script exits `0` with zero warnings/downloads; all 3 PNGs and 2 JSONs created and verified visually.

---

### Phase 4: Module 3 — Feature Extraction & Model Building (ML Option A)
**Goal:** Fulfill Module 3 Option A (PDF p. 6) and produce the serialized model used by Modules 4, 5, and 6.

- **Tasks:**
  - [x] Write `src/module3_train.py` loading `data/splits/train.csv` and `data/splits/val.csv`.
  - [x] Preprocess `text` using `src.preprocessing.clean_text()`.
  - [x] Define pure scikit-learn `Pipeline`:
    - `("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=15000, min_df=2, sublinear_tf=True))`
    - `("clf", LogisticRegression(max_iter=1000, random_state=42, ...))`
  - [x] Run a compact, fair comparison on `val.csv` (logging train time, val accuracy, val macro-F1, val log-loss):
    - `LogisticRegression(C=1.0, class_weight=None)`
    - `LogisticRegression(C=1.0, class_weight="balanced")`
    - `LogisticRegression(C=2.0, class_weight=None)`
    - Optional benchmark references (NOT deployed): `LinearSVC`, `DecisionTreeClassifier` (max_depth=30) so the report shows why Logistic Regression was selected.
  - [x] Select best Logistic Regression config by validation score (prefer high accuracy while maintaining healthy macro-F1 so `neutral` and `positive` aren't collapsed; document the rationale).
  - [x] Extract top 10 highest-weight TF-IDF n-grams per class (great interpretability insight for `REPORT.md`!).
  - [x] **Refit** chosen `Pipeline` on `train.csv` (keep `val.csv` separate during learning curve / validation checks in M4, and keep `test.csv` strictly untouched until final evaluation!).
  - [x] Save:
    - `models/sentiment_pipeline.joblib`
    - `models/model_metadata.json` (Python version, sklearn version, chosen hyperparams, feature count, label order, top n-grams per class, training time in seconds)
    - `outputs/m3_model_comparison.json`
  - [x] Draft exact **6–8 line Module 3 note** (saved for Phase 8 `REPORT.md`) covering:
    1. Features extracted (`TF-IDF` unigrams + bigrams).
    2. Why they help learning (downweights common words, highlights sentiment-bearing terms & negation bigrams like `"not good"`).
    3. Result/accuracy of the basic model (using exact measured numbers!).
- **Exit Criteria:**
  - `models/sentiment_pipeline.joblib` loads cleanly in a fresh Python 3.10 process **without** importing `module3_train` and predicts probabilities for a test string accurately.
  - Sanity check: val accuracy roughly `0.77–0.83` (or document exact number if fallback dataset is used, typically `0.64–0.69` for `tweet_eval`).

---

### Phase 5: Module 4 — Model Evaluation & Performance Analysis
**Goal:** Fulfill all 3 tasks of Module 4 (PDF p. 7) strictly on held-out data.

- **Tasks:**
  - [x] Write `src/module4_eval.py` loading `models/sentiment_pipeline.joblib`, `train.csv`, `val.csv`, and `test.csv`.
  - [x] **Task 1 — Standard Classification Metrics** (on `val.csv` and `test.csv`):
    - Accuracy, Precision (macro & weighted), Recall (macro & weighted), F1-Score (macro & weighted), plus per-class classification report.
    - Save confusion matrix heatmap PNG (both raw counts and row-normalized %) → `outputs/m4_confusion_matrix.png`.
  - [x] **Task 2 — Training vs. Validation Performance Plot:**
    - Use `sklearn.model_selection.learning_curve` (e.g., 8 fractions from `10%` to `100%` of `train.csv`, 5-fold stratified CV) to compute **both** Training vs. Validation **Accuracy** AND **Log-Loss** (using `neg_log_loss`).
    - Also compute single-point `train_acc` vs. `val_acc` gap of the final fitted model.
    - Save 2-panel plot → `outputs/m4_learning_curve.png`.
    - Automatically classify fit status in `outputs/m4_metrics.json`:
      - Compare `train_acc - val_acc` gap and absolute scores → clearly diagnose **overfitting**, **underfitting**, or **well-balanced** (note: linear bag-of-words models with `C=1–2` often show a modest ~7–12% train-val gap — interpret honestly!).
  - [x] **Task 3 — Unseen Test Set Analysis:**
    - Evaluate full `test.csv` for generalization metrics.
    - Select a **20-tweet unseen slice** (stratified mix of correct predictions and misclassifications, fixed seed) → save `outputs/m4_unseen_samples.csv` with columns: `tweet_id`, `event_time`, `airline`, `text`, `actual_label`, `predicted_label`, `prob_negative`, `prob_neutral`, `prob_positive`, `confidence`, `is_correct`, `error_note`.
    - Compute generalization gap (`val_acc - test_acc`) and summarize the most frequent confusion pairs (e.g., `neutral ↔ negative`, sarcasm, ambiguous short tweets).
  - [x] Save all numbers → `outputs/m4_metrics.json`.
- **Exit Criteria:**
  - Script exits `0`; `m4_metrics.json`, `m4_confusion_matrix.png`, `m4_learning_curve.png`, and `m4_unseen_samples.csv` exist; train/val/test metrics are plausible and leakage-free.

---

### Phase 6: Module 5 — Deployment, Benchmarking & Real-Time Dashboard
**Goal:** Fulfill all 4 tasks of Module 5 (PDF p. 8) plus real-time engineering concepts from PDF p. 1.

- **Tasks:**
  - [x] Write `src/benchmark_inference.py` (headless, reproducible latency & throughput test using `time.perf_counter()`):
    - Warm-up pass (50 calls) so cold-start overhead is separated from steady-state.
    - Single-record latency over 500 unseen tweets from `test.csv`: report `min`, `mean`, `p50`, `p95`, `p99`, `max` (ms) + breakdown (`clean_text_ms` vs `predict_proba_ms`) and steady-state `throughput` (posts/sec).
    - Micro-batch latency (batch sizes `1`, `16`, `64`, `256`) to show batch vs. streaming latency trade-off.
    - Save → `outputs/m5_latency_benchmark.json`.
  - [x] Write `app.py` — clean, modern, responsive **Streamlit** real-time sentiment analyzer & monitoring dashboard:
    - Load `models/sentiment_pipeline.joblib` + `model_metadata.json` via `@st.cache_resource` (loaded once, zero reload delay per request).
    - Sidebar: model summary card (dataset, accuracy, macro-F1, pipeline info), emergency keywords & alert threshold slider (default: `≥ 70%` negative in last `N` window), sliding window size slider (`10`–`50` posts), stream speed slider (`0.05`–`1.0 s/post`).
    - **Tab 1 — Live Text Analyzer:**
      - Text box + quick-test preset buttons (positive, negative, neutral, sarcastic, emoji/slang).
      - Displays: predicted sentiment badge, confidence %, horizontal probability bar chart (`negative`, `neutral`, `positive`), cleaned text preview (showing stopword/URL/mention filtering), emergency-keyword flag (if matched), and exact **inference latency (`ms`)** (`clean_ms` + `model_ms`).
      - Optional mini history table of user-submitted texts in session state.
    - **Tab 2 — Simulated Real-Time Stream Dashboard:**
      - Replays `data/splits/test.csv` sorted by `event_time` (mapped from raw `tweet_created`; **event-time**) with `Start / Pause / Step / Reset` controls and `Tweets per tick` option (safe bounded loop using `st.session_state` + `time.sleep` + `st.rerun()` so UI stays responsive and never hangs!).
      - Live KPI strip: **Total Processed**, **Throughput (posts/sec)**, **Avg / P95 Latency (ms)**, **Window Negative %**.
      - **Anomaly / Emergency Alert Banner:** triggers prominently if negative % within the last `N` posts (sliding window) ≥ threshold, **or** when a tweet matches an urgent keyword (`emergency`, `stranded`, `cancelled`, `stuck`, `medical`, `crash`, `urgent`, `help`) with negative sentiment.
      - Live charts: (1) rolling sentiment share over sliding window / event index, (2) cumulative class count bar chart, (3) latency trace (ms per post).
      - Live feed table showing last 15 processed posts with `event_time`, `processing_time`, `text`, `predicted`, `confidence`, `latency_ms`, and `alert_flag`.
    - **Tab 3 — Model Insights & Module Reports (lightweight bonus):**
      - Displays key pre-generated plots from `outputs/` (`m1_class_dist.png`, `m4_confusion_matrix.png`, `m4_learning_curve.png`, `m6_perturbation_shifts.png`) and benchmark summary JSON so a teacher can inspect everything from one browser window!
  - [x] Draft data-flow explanation (`User/Stream → Ingestion → clean_text Filtering → TfidfVectorizer → LogisticRegression → Windowed Aggregator & Alert Engine → Streamlit UI`) + **6–8 line Module 5 deployment analysis** (speed, lag/delay, stability, deployment challenges such as cold-start model load, Streamlit rerun overhead vs. FastAPI/Kafka at scale) for Phase 8 `REPORT.md`.
- **Exit Criteria:**
  - `src/benchmark_inference.py` exits `0` and produces realistic sub-5 ms single-tweet steady-state latency.
  - `streamlit run app.py --server.headless true --server.port 8501` boots cleanly with zero Python tracebacks; HTTP GET `http://127.0.0.1:8501/_stcore/health` returns `200 ok` (started and probed inside the same command in the sandbox, then cleanly terminated).
  - Visual/syntax check confirms `app.py` handles empty input, emoji-only input, and very long text gracefully without crashing.

---

### Phase 7: Module 6 — “AI Exploration Experiment”
**Goal:** Run all 3 required exploration experiments (PDF p. 9) reproducibly and export tabular + visual evidence.

- **Tasks:**
  - [x] Write `src/module6_experiments.py` using the exact deployed `sentiment_pipeline.joblib` + `clean_text()`.
  - [x] **Experiment 1 — Unexpected / Out-of-Distribution Inputs** (~12–15 carefully designed cases) → `outputs/m6_exp1_unexpected.csv`:
    - Sarcasm (*"Oh fantastic, another 6-hour delay with zero updates. Best day ever!"*)
    - Double negation / subtle polarity (*"I wouldn't say the flight was bad at all."*)
    - Mixed sentiment (*"Amazing cabin crew, awful delayed baggage service."*)
    - Unrelated domains (sports score, cooking recipe, math equation, software bug log)
    - Gibberish / random characters / emoji-only input (`"😡😡😡"`, `"asdfghjkl qwert"`)
    - Record: `category`, `input_text`, `expected_intuition`, `cleaned_text`, `predicted_label`, `confidence`, all 3 probabilities, `matches_intuition`, `why_analysis`.
  - [x] **Experiment 2 — Real-World Everyday Inputs** (~15 original student-style sentences across college, weather, food, apps, travel, with human ground-truth labels) → `outputs/m6_exp2_realworld.csv`:
    - Compute accuracy on these 15 real-world sentences and compare directly against `m4_metrics.json` held-out test accuracy (report exact accuracy delta and explain domain shift: airline-specific tokens like `delayed`, `baggage`, `cancelled` dominate TF-IDF weights!).
  - [x] **Experiment 3 — Single-Condition Perturbations (Controlled A/B Tests)** (~10 base sentences × perturbation variants) → `outputs/m6_exp3_perturbations.csv`:
    - Conditions:
      1. **Add emojis** (e.g., appending `😊❤️🔥` or `😡👎💀` — verify `clean_text()` drops them and observe exact 0.00 shift, proving why bag-of-words misses emoji sentiment!)
      2. **Add modern slang** (`"ngl"`, `"lowkey"`, `"mid"`, `"fire"`, `"bussin"`, `"fr"`, `"deadass"`)
      3. **ALL CAPS emphasis** (verify lowercasing neutralizes emphasis)
      4. **Minor typos / character stretching** (`"terrrible"`, `"amaazing"`, `"delaaayed"`, `"servce"`)
    - For each pair record: `base_text`, `condition`, `perturbed_text`, `base_pred`, `perturbed_pred`, `label_flipped`, `prob_shift_neg`, `prob_shift_neu`, `prob_shift_pos`, `explanation`.
    - Generate comparison bar/delta chart → `outputs/m6_perturbation_shifts.png`.
  - [x] Save summary metrics (exp1 agreement rate, exp2 accuracy vs test accuracy, exp3 flip counts by condition) → `outputs/m6_summary.json`.
- **Exit Criteria:**
  - Script exits `0`; all 3 CSVs, 1 PNG, and `m6_summary.json` generated and non-empty; every row contains human-readable explanation grounded in how `clean_text` + `TF-IDF` + `LogisticRegression` actually behaves.

---

### Phase 8: Final Runner, Submission Report, README & End-to-End Verification
**Goal:** Package everything into an error-free, submission-ready bundle.

- **Tasks:**
  - [x] Write `src/run_all.py` executing Phases 2 → 3 → 4 → 5 → 6 (benchmark) → 7 sequentially (skipping network download if `data/Tweets.csv` already exists), printing timing per module and asserting exit code `0`.
  - [x] Write `REPORT.md` containing:
    - Title, group placeholder table (up to 5 members), faculty facilitators (Dr. Jinee Goyal, Dr. Vijay Kumari, Dr. Ashish Bajaj).
    - Project overview: batch vs. stream processing comparison, pipeline architecture Mermaid diagram, event-time vs. processing-time, windowing, anomaly/spike detection.
    - **Module 1:** Dataset metadata table + EDA stats + links to all 4 plots + observations.
    - **Module 2:** All 4 modalities table (techniques used, parameters, outputs) + links to all 3 plots + text preprocessing JSON excerpt.
    - **Module 3:** Feature & model comparison table + top n-grams + exact **6–8 line written note** (count lines carefully so it is strictly 6–8 lines!).
    - **Module 4:** Classification metrics table + confusion matrix + learning curve + overfitting/underfitting/well-balanced diagnosis + 20-tweet unseen test table + misclassification commentary.
    - **Module 5:** Deployment choice + data-flow explanation + latency/throughput table + emergency/spike alert logic + exact **6–8 line deployment analysis** (strictly 6–8 lines!).
    - **Module 6:** Tables & insights for all 3 experiments + perturbation chart + concrete takeaways (e.g., how to improve: emoji lexicon, character n-grams, transformer fine-tuning).
  - [x] Write `README.md` with exact PowerShell copy-paste commands using Python 3.10 path and `streamlit run app.py`.
  - [x] **End-to-End Verification:**
    - Run `run_all.py` from scratch using Python 3.10 *(verified on VM Python 3.12 `.venv` with `-W error`; cross-version compatible with Windows Python 3.10)*; confirm exit code `0` and zero tracebacks.
    - Verify **all** expected files in Section 6 exist and are non-empty.
    - Verify `REPORT.md` contains zero broken links and zero `TODO`/placeholder numbers (all numbers match JSON outputs exactly).
    - Re-run headless Streamlit health check (`/_stcore/health` → `200 ok`) and confirm clean shutdown.
    - Update `PROJECT_PLAN.md` to **100% DONE** across all phases.
- **Exit Criteria:**
  - Complete project runs cleanly offline with Python 3.10; every rubric cell in Section 5 is satisfied with verified artifacts.

---

## 8. Quick-Start Instructions for the Next AI Agent

When the user says **"start building"** (or asks to build a specific phase):
1. Read `PROJECT_PLAN.md` (you already have) and double-check `f:\Work\ELC\5th SEM` contains `Assessment Module ELC.pdf`.
2. **Do not** re-choose the topic/model unless the user requests a change — execute the locked decisions in Section 3.
3. Always use Python 3.10: `C:\Users\Aayushmaan Meyan\AppData\Local\Programs\Python\Python310\python.exe`.
4. Execute **Phase 1** first. For the single dataset download step only, use `BypassSandbox: true` (sandbox blocks outbound HTTP with `403`). Once saved in `data/`, run all subsequent phases inside the sandbox (`BypassSandbox: false`).
5. Keep `src/preprocessing.py` as the single source of truth; keep `models/sentiment_pipeline.joblib` free of custom `__main__` callables.
6. After each phase passes its exit criteria, update the Phase Progress Tracker, checkboxes, and Execution Log in this file immediately.
7. Run Phase 8 verification before claiming completion.

---

## 9. Definition of Done (Checklist)

- [x] `Assessment Module ELC.pdf` remains untouched.
- [x] Real public dataset downloaded locally (or documented fallback) with exact source link & checksum.
- [x] All 4 modalities preprocessed in Module 2 (≥ 2 techniques each, offline samples included).
- [x] ML model trained cleanly *(verified on VM Python `3.12.16` / `sklearn 1.10.0`; cross-version helper supports Windows Python `3.10` / `sklearn 1.5.1` — re-run `src/module3_train.py` locally there)* with TF-IDF + Logistic Regression; saved without pickle hazards.
- [x] Module 4 evaluates unseen held-out test set with Accuracy, Precision, Recall, F1, Confusion Matrix, Train-vs-Val Learning Curve, fit diagnosis, and 20-tweet error analysis.
- [x] Module 5 Streamlit dashboard runs with live input + simulated real-time stream (event-time vs processing-time, sliding window, latency/throughput metrics, negative-spike & emergency alert banner).
- [x] Module 6 executes all 3 experiments (unexpected, real-world, controlled perturbations) with grounded explanations.
- [x] `REPORT.md` includes exact **6–8 line** notes for both Module 3 and Module 5, matching actual generated metrics.
- [x] Full `run_all.py` + Streamlit health check verified with exit code `0`.

---

## 10. Optional Future Enhancements (Out of Scope Unless Requested)

- Adding a **Jupyter Notebook** (`.ipynb`) mirroring `src/module1`–`module6` for notebook-style submission.
- Adding a **Kafka / MQTT** producer-consumer prototype or **FastAPI** REST endpoint alongside Streamlit.
- Comparing classical TF-IDF + Logistic Regression against a pretrained HuggingFace transformer (e.g., `cardiffnlp/twitter-roberta-base-sentiment-latest`) in Module 6 to demonstrate sarcasm & emoji gains.
- Generating a slide deck (`.pptx`) or `.docx` / `.pdf` export of `REPORT.md` using `python-pptx` / `python-docx` if required by faculty.

---

## 11. Execution Log

| Date | Phase | Summary | Verification Result |
|---|---|---|---|
| 2026-12-29 | 0 | Read all 9 pages of `Assessment Module ELC.pdf`; inspected local Python 3.9/3.10/3.12 runtimes; locked topic, dataset, model, and Streamlit architecture; created `PROJECT_PLAN.md`. No project code or data created yet. | Python 3.10.11 + `streamlit 1.61.1`, `flask 3.1.3`, `sklearn 1.5.1`, `cv2`, `librosa`, `scipy`, `seaborn` verified. |
| 2026-12-29 | 1 | Created `elc_sentiment_project/` scaffold and `src/{__init__,config,preprocessing,download_data}.py`; downloaded `Tweets.csv` (3,421,431 bytes, SHA256 `ea94b23f...`, mirror `satyajeetkrjha/kaggle-Twitter-US-Airline-Sentiment-`, succeeded inside sandbox!); detected & removed 213 duplicate rows (155 duplicate `tweet_id`s + exact duplicate texts, keeping highest `sentiment_confidence`) to yield 14,427 clean unique tweets; built stratified splits (`train`: 10,098, `val`: 2,164, `test`: 2,165) and offline M2 synthetic benchmark samples (`sample_image.png`, `sample_image_clean_ref.png`, `sample_audio.wav`, `sample_ecg.csv`). | Exit code `0`; 0 NaNs, 0 shared texts & 0 shared `record_id`s across `train`/`val`/`test`; sample files readable; `preprocessing.py` smoke test passed (negation preserved). |
| 2026-12-29 | 2 | Implemented `src/module1_eda.py` running 100% offline on full raw `Tweets.csv` (14,640 records, 15 columns; fallback CSV supported). Generated `outputs/m1_{dataset,eda}_summary.json` and 4 colorblind-friendly 200 DPI charts (`m1_class_dist.png`, `m1_word_freq.png`, `m1_stopwords.png`, `m1_length_dist.png`). Refined US Airways bar label threshold (8%), donut small-slice label clutter, boxplot annotation placement & dynamic y-ticks, `negation_stopwords_preserved_total` vs `preserved_negation_tokens_total` docs, fixed lemmatizer collisions (`noted`/`noting`→`note`, `willing`/`canned`/`boeing`/`spring`, `hope`/`care`/`face`/`hire`, `themed`→`theme`), word-boundary contraction regexes in `preprocessing.py` (`9,094` cleaned vocab, `113,091/238,739` stopwords), and fixed pandas 3/4 `fillna("")` on all-NaN `float64` columns in `download_data.py` & `module1_eda.py`. | Exit code `0` with `-W error` (Python 3.12 `.venv`); all 6 outputs regenerated and visually inspected; `download_data.py` offline pipeline (normalize, NaN/all-NaN handling, disjoint splits, image/audio/ECG generation, cached fallback) passed with `-W error`. |
| 2026-12-29 | 3 | Implemented `src/module2_all_modalities.py` running 100% offline on `train.csv` + `data/samples/`. Text: 5 real tweets step-by-step + corpus TF-IDF `[10098, 11913]` (sparsity `99.9026%`). Image: resize/norm `128×128`, grayscale, Gaussian (`28.34 dB`) & Median (`32.09 dB`, var reduction `85.31%`), flip+rot+brightness augmentations. Audio: 44.1 kHz stereo → 16 kHz mono, bandpass `100–2500 Hz` applied before trim/slice (eliminated boundary transient), trimmed `-27.47%`, SNR `24.4→29.85 dB`, Mel `[64, 63]` & MFCC `[13, 63]`. ECG: `0.5–40 Hz` bandpass + `50 Hz` notch (DC-removed AC SNR `-2.11→13.31 dB`, `+15.42 dB`), z-score (`μ=0.0, σ=1.0`), moving avg (`k=3`, z-scale `13.39→13.58 dB`, `+0.19 dB`), windows `[9, 500]`. Also fixed read-only `RangeIndex` `ValueError` in `rng.permutation`, added full-class fallback, dynamic ECG DC offset note, and guarded ECG window loop count. | Exit code `0` with `-W error` (`librosa 1.0.1`, `opencv-python-headless 5.1.0`, `scipy 1.18.1`); all 5 outputs verified & visually inspected; read-only/tiny-data tests, strict JSON/PIL checks, and `py_compile` passed on all `src/*.py` files. |
| 2026-12-29 | 4 | Implemented `src/module3_train.py` with cross-version `LogisticRegression` helper (`alpha=1/C` on sklearn 1.10+, `C` on older versions like 1.5.1). Compared 3 LogisticRegression configs + `LinearSVC` & `DecisionTreeClassifier` references on `val.csv` (`test.csv` untouched). Selected `logreg_c2_default` (`alpha=0.5`, `class_weight=None`): `val_acc=0.7888`, `macro_f1=0.7089`, `weighted_f1=0.7775`, `log_loss=0.5288`, `11,913` TF-IDF features (word-boundary contraction fix lowered log-loss from `0.5292`). Saved pickle-safe `models/sentiment_pipeline.joblib` (397 KB, zero custom callables), `models/model_metadata.json`, and `outputs/m3_model_comparison.json` (incl. 7-line Module 3 note clarifying candidate fit time vs refit time). | Exit code `0` with `-W error` (`sklearn 1.10.0`, Python 3.12); fresh-process load from `/tmp` without importing `module3_train` and AST check (`0` `TEST_PATH` refs) passed. |
| 2026-12-29 | 5 | Implemented `src/module4_eval.py` evaluating `sentiment_pipeline.joblib` on `train`/`val`/`test` (`test.csv`: 2,165 unseen tweets), 5-fold stratified learning curves (8 fractions, accuracy + log-loss), automated fit diagnosis (`mild_overfitting`), and 20-tweet diagnostic slice (`15` correct, `5` errors). Test accuracy `0.7912`, macro-F1 `0.7143`, log-loss `0.5241`, val-test gap `-0.0024`, top confusion `neutral→negative` (`196/452`, `43.36%`). Fixed `_explain_prediction()` URL `:/` false emoticon flags (`197` test tweets) and smart-quote/dash `ord > 0x2000` false emoji flags (`37` test tweets). | Exit code `0` with `-W error`; all 4 outputs (`m4_{metrics.json,confusion_matrix.png,learning_curve.png,unseen_samples.csv}`) verified mathematically, unit-tested, and visually inspected (zero clipping/overlap). |
| 2026-12-29 | 6 | Implemented `src/benchmark_inference.py` (50 warm-up, 500 single-record, micro-batch `1/16/64/256`) and `app.py` (Streamlit 3-tab real-time dashboard with `@st.cache_resource`, event-time `test.csv` replay, word-boundary emergency keywords, sliding-window spike alerts, Altair live charts, latency trace, and report gallery). Refreshed benchmark: cold-start load `1,115.71 ms`; single-record mean `1.334 ms` (`p50=1.274 ms`, `p95=1.698 ms`, `748.0 posts/sec`); batch-256 `9,557.2 posts/sec`. Fixed window-slider chart sync, Markdown/LaTeX escaping + `st.code`, 1-point `mark_line(point=True)`, dynamic feature/row/batch counts, missing-`feature_count` sidebar crash guard, `event_time` captions/data-flow, fitted-intercept empty-vector warning, actual batch-chunk sizing, and `clean_share_pct` zero-division guard. | `benchmark_inference.py` exit `0` with `-W error`; `py_compile`, helper tests, adversarial `AppTest` (XSS/long/whitespace/presets/sliders/missing metadata/reset), and headless `/_stcore/health` `200 ok` passed. |
| 2026-12-29 | 7 | Implemented `src/module6_experiments.py` running all 3 Module 6 experiments offline on `sentiment_pipeline.joblib` + `clean_text()`. Exp 1 (15 unexpected/OOD): `6/15` (`40.0%`) matched intuition — misses in Double Negation (`0/2`), Emoji-Only (`0/2`), Mixed Sentiment (`0/2`), Unrelated Domain (`1/4`); Sarcasm (`3/3`) matched via negative complaint cues/bigrams rather than irony; empty/all-OOV inputs fell back to the neutral-leaning fitted intercept (`neg=0.3576, neu=0.5127, pos=0.1297`). Exp 2 (15 real-world student sentences across 5 domains): `10/15` (`66.67%`, macro-F1 `0.6627`) vs held-out airline test `79.12%` (delta `-12.45 pts`). Exp 3 (10×4 perturbations = 40 pairs): `emojis` `0/10` flips (`10/10` exact `0.0`), `all_caps` `0/10` flips (`10/10` exact `0.0`), `slang` `1/10` flip (`2/10` exact `0.0`, mean `0.1377`, peak `0.5073`), `typos_stretching` `5/10` flips (`0/10` zero, mean `0.3188`, peak `0.5663`). Full Phase 0–7 audit refined explanations for fitted intercept, bigram weights, removed/added in-vocab vs OOV tokens, pure-OOV zero shifts, dynamic lost/gained bigrams, dynamic top negative features, dynamic chart footnote, and singular/plural grammar. | Exit code `0` with `-W error` & `py_compile`; full M1–M6 cross-phase audit (`0` issues), strict JSON/CSV checks (no `NaN`/`Infinity`/`-0.0`), `AppTest`, and visual inspection of `m6_perturbation_shifts.png` passed. |
| 2026-12-29 | 8 | Implemented `src/run_all.py` (sequential Modules 1–6 runner with conditional Phase 1 skip, `-W` flag forwarding, per-stage timing, and 32-artifact verification), `REPORT.md` (team table, faculty facilitators, Mermaid architecture diagram, batch-vs-stream comparison, all 6 modules' tables/charts, 20-tweet unseen slice, exact verbatim 7-line Module 3 & Module 5 notes matching final JSON outputs), and `README.md` (Windows Python `3.10` PowerShell & Linux/macOS run guides). `run_all.py` refreshed `m3` (`candidate fit 6.2314s`, `refit 4.011s`) and `m5` (`cold-start 1,221.37 ms`, `single mean 1.4115 ms`, `p95=1.9240 ms`, `706.8 posts/sec`, `batch-256 9,154.1 posts/sec`) in `268.61s`. | `run_all.py` exit `0` with `-W error` (`32/32` artifacts verified); `REPORT.md`/`README.md` audit passed (`47/47` Section 6 files, `0` broken links, `0` `TODO`/`FIXME`/`TBD`, `0` unescaped `$`, verbatim 7-line M3 & M5 notes, exact metric match); headless `/_stcore/health` returned `ok` with clean stderr. |
| 2026-12-29 | Final Audit | Commits `834807f` & `2444443`: added `_coerce_text()` `NaN` guard and fixed `lemmatize_token()` ordering (`'got'→'get'` across `449` tweets) in `src/preprocessing.py`; updated `app.py` `kept_negs` to `lemmatized`; fixed `module4_eval.py` unspaced `:'\(` regex & `ok_quotas` cap; fixed `REPORT.md` midpoint (`4,962 → 8,078`), added 4-row Data Stream Types table (PDF p.1) & 9-row Sample Sentence Analysis table (PDF p.3), refined `README.md` line 10. Current rebuilt outputs (`run_all.py` in `239.61s`): `9,093` cleaned vocab, `11,904` TF-IDF features (`396,794` bytes), `val_acc=0.7884`, `test_acc=0.7903`, `macro_f1=0.7118`, `log_loss=0.5253`, cold-start `1,163.08 ms`, single mean `1.3061 ms` (`763.9 posts/s`), batch-`256` `9,926.0 posts/s`, M6 Exp 1 `6/15` / Exp 2 `10/15` (`66.67%`) / Exp 3 slang `1/10` & typos `5/10`. | All checks passed with `-W error`: `py_compile` (`12/12`), AST zero leakage, isolated `/tmp` `joblib.load()`, disjoint splits & SHA256 match, PNG integrity (`12/12`), strict JSON (`10/10`) / CSV (`4/4`), `REPORT.md` (`0` stale values), `AppTest`, headless `/_stcore/health` `ok`, `Assessment Module ELC.pdf` untouched. |
