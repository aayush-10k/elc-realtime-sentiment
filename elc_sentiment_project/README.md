# Real-Time Social Media Sentiment Analyzer

End-to-end **Real-Time Data Analysis** project implementing all 6 modules of `Assessment Module ELC.pdf`:

1. **Module 1 (EDA):** Twitter US Airline Sentiment exploration (`14,640` raw tweets; `14,427` unique in splits), class/airline/negative-reason/event-time plots, word frequencies, stopwords, and length distributions.
2. **Module 2 (All 4 Modalities Preprocessing):** Offline preprocessing pipelines for **Text**, **Image**, **Audio**, and **ECG** signals.
3. **Module 3 (Feature Extraction & ML Model):** Pure scikit-learn `TfidfVectorizer` (unigrams + bigrams, `sublinear_tf=True`) + `LogisticRegression` pipeline (`models/sentiment_pipeline.joblib`, zero custom callables for pickle safety).
4. **Module 4 (Evaluation & Analysis):** Held-out validation/test metrics, confusion matrix, 5-fold stratified learning curves (accuracy & log-loss), fit diagnosis, and a 20-tweet unseen error-analysis slice.
5. **Module 5 (Real-Time Deployment & Dashboard):** Streamlit 3-tab app (`app.py`) with live single-text analyzer, event-time stream replay dashboard, sliding-window negative spike & emergency keyword alerts, latency/throughput tracking, and report gallery.
6. **Module 6 (AI Exploration Experiments):** Unexpected/OOD stress tests (`15`), student-authored real-world domain-shift tests (`15`), and controlled single-condition perturbations (`10 × 4 = 40` pairs) with probability-shift heatmap.

> **Primary Modality:** `Textual Data` (real tweets from [Twitter US Airline Sentiment](https://www.kaggle.com/datasets/crowdflower/twitter-airline-sentiment)).  
> **Module 2 Image / Audio / ECG Samples:** Deterministic synthetic benchmark files stored locally in `data/samples/` so the entire project runs **100% offline** after Phase 1.

---

## Folder Structure

```text
elc_sentiment_project/
├── app.py                         # Module 5 Streamlit real-time sentiment dashboard
├── REPORT.md                      # Submission-ready report covering all 6 modules
├── README.md                      # Run instructions and project guide (this file)
├── data/
│   ├── Tweets.csv                 # Raw Twitter US Airline Sentiment dataset
│   ├── dataset_metadata.json      # Source URL, SHA256 checksum, split & sample metadata
│   ├── splits/                    # Fixed stratified 70/15/15 splits (train, val, test)
│   └── samples/                   # Offline synthetic Image, Audio & ECG benchmarks
├── models/
│   ├── sentiment_pipeline.joblib  # Serialized pure sklearn Pipeline
│   └── model_metadata.json        # Runtime versions, hyperparams, top n-grams, metrics
├── outputs/
│   ├── m1_*                       # Module 1 EDA JSON summaries & 4 PNG plots
│   ├── m2_*                       # Module 2 JSON summaries & 3 PNG modality grids
│   ├── m3_model_comparison.json   # Module 3 candidate table & 7-line note
│   ├── m4_*                       # Module 4 metrics JSON, 2 PNG plots & 20-row CSV
│   ├── m5_latency_benchmark.json  # Module 5 latency/throughput JSON & 7-line note
│   └── m6_*                       # Module 6 3 experiment CSVs, PNG chart & summary JSON
└── src/
    ├── __init__.py
    ├── config.py                  # Central paths, RANDOM_STATE=42, labels, thresholds
    ├── preprocessing.py           # Shared pure-Python cleaner (no NLTK required)
    ├── download_data.py           # Phase 1 dataset download, splits & M2 samples
    ├── module1_eda.py             # Module 1 EDA & plots
    ├── module2_all_modalities.py  # Module 2 Text/Image/Audio/ECG preprocessing
    ├── module3_train.py           # Module 3 TF-IDF + LogisticRegression training
    ├── module4_eval.py            # Module 4 metrics, confusion matrix & learning curves
    ├── benchmark_inference.py     # Module 5 headless latency/throughput benchmark
    ├── module6_experiments.py     # Module 6 unexpected/real-world/perturbation tests
    └── run_all.py                 # Sequential end-to-end runner (Phases 2–7)
```

---

## Quick Start — Windows PowerShell (Python 3.10)

The verified local Windows runtime uses Python `3.10.11` (`scikit-learn 1.5.1`, `streamlit 1.61.1`, `librosa 0.10.2`), which owns `streamlit.exe` on `PATH`:

```powershell
# 1. Navigate to the project folder
cd "f:\Work\ELC\5th SEM\elc_sentiment_project"

# 2. Set the verified Python 3.10 interpreter path
$PY = "C:\Users\Aayushmaan Meyan\AppData\Local\Programs\Python\Python310\python.exe"

# 3. (Recommended on Windows Python 3.10 / sklearn 1.5.1)
#    Re-run the full offline pipeline once so models/sentiment_pipeline.joblib
#    matches your local scikit-learn version with zero version-mismatch warnings.
& $PY src\run_all.py

#    Optional strict-warning verification run:
#    & $PY -W error src\run_all.py

# 4. Launch the interactive real-time Streamlit dashboard
& $PY -m streamlit run app.py
```

Open the local URL printed by Streamlit (typically `http://localhost:8501`).

> **Note on `models/sentiment_pipeline.joblib`:** The repository copy was generated with Python `3.12` / `scikit-learn 1.10`. When running on Windows Python `3.10` / `scikit-learn 1.5.1`, run `& $PY src\module3_train.py` (or `& $PY src\run_all.py`) once locally before launching `app.py`. `src/module3_train.py` automatically uses `alpha=1/C` on `sklearn 1.10+` and `C` on older versions like `1.5.1`.

### Linux / macOS (Virtual Environment)

```bash
cd elc_sentiment_project
.venv/bin/python -W error src/run_all.py
.venv/bin/streamlit run app.py
```

---

## Running Individual Modules

All commands assume the working directory is `elc_sentiment_project/`. Replace `python` with `$PY` on Windows or `.venv/bin/python` on Linux/macOS:

| Stage | Command | Network Needed? | Main Outputs |
|---|---|---|---|
| **Phase 1 — Data & Splits** | `python src/download_data.py` | Only if `data/Tweets.csv` is absent | `data/Tweets.csv`, `data/splits/*.csv`, `data/samples/*`, `data/dataset_metadata.json` |
| **Module 1 — EDA** | `python src/module1_eda.py` | Offline | `outputs/m1_*.json`, `outputs/m1_*.png` (4 plots) |
| **Module 2 — All 4 Modalities** | `python src/module2_all_modalities.py` | Offline | `outputs/m2_text_demo.json`, `outputs/m2_summary.json`, `outputs/m2_*.png` (3 grids) |
| **Module 3 — Train Model** | `python src/module3_train.py` | Offline | `models/sentiment_pipeline.joblib`, `models/model_metadata.json`, `outputs/m3_model_comparison.json` |
| **Module 4 — Evaluate Model** | `python src/module4_eval.py` | Offline | `outputs/m4_metrics.json`, `outputs/m4_*.png` (2 plots), `outputs/m4_unseen_samples.csv` |
| **Module 5 — Benchmark** | `python src/benchmark_inference.py` | Offline | `outputs/m5_latency_benchmark.json` |
| **Module 5 — Live Dashboard** | `streamlit run app.py` | Offline | Interactive web app (Live Analyzer, Stream Replay, Insights Gallery) |
| **Module 6 — AI Experiments** | `python src/module6_experiments.py` | Offline | `outputs/m6_*.csv` (3 tables), `outputs/m6_perturbation_shifts.png`, `outputs/m6_summary.json` |

`src/run_all.py` automatically skips Phase 1 downloading when `data/Tweets.csv` (or the `tweet_eval` fallback CSV), `data/splits/`, and `data/samples/` already exist locally.

---

## Design Highlights & Notes

- **No NLTK dependency:** `src/preprocessing.py` uses pure Python (regex HTML unescaping, URL/`@mention` stripping, hashtag `#` removal, word-boundary contraction expansion including curly apostrophes, negation-preserving `MODEL_STOPWORDS`, and rule-based lemmatization) so the project runs completely offline without corpus downloads.
- **Pickle-safe serialization:** `clean_text()` is called explicitly before `pipeline.predict()` / `predict_proba()` rather than wrapping it inside `FunctionTransformer`, avoiding `AttributeError` when loading in `app.py` or external processes.
- **Zero test-set leakage:** Stratified `70% / 15% / 15%` splits (`train=10,098`, `val=2,164`, `test=2,165`) are disjoint on both `record_id` and exact `text`. `src/module3_train.py` never imports or reads `test.csv`.
- **Dashboard event-time replay:** Tab 2 replays `data/splits/test.csv` sorted chronologically by `event_time` (mapped from raw `tweet_created`) while stamping wall-clock UTC `processing_time`, tracking sliding-window negative `%` and word-boundary emergency keywords.
- **Known upstream dataset quirks (left untouched):** `159` raw tweets contain Crowdflower's `"Late Flightr"` anonymization artifact, and tweet `570232676491202561` carries `airline="Delta"` while mentioning `@JetBlue`.
- **Full Submission Write-Up:** See [`REPORT.md`](REPORT.md) for all metrics, charts, verbatim 7-line Module 3 & Module 5 notes, architecture diagram, and Module 6 experiment tables.
