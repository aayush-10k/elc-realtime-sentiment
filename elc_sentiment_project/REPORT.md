# Real-Time Social Media Sentiment Analyzer — ELC Project Report

**Course Activity:** Real-Time Data Analysis (`Assessment Module ELC.pdf`)  
**Chosen Application:** Real-Time Social Media Sentiment Analyzer (Primary Modality: **Textual Data**)  
**Faculty Facilitators:** Dr. Jinee Goyal, Dr. Vijay Kumari, Dr. Ashish Bajaj  
**Submission Folder:** `elc_sentiment_project/` · **Runner:** [`src/run_all.py`](src/run_all.py) · **Setup Guide:** [`README.md`](README.md)

### Team Details (Maximum 5 Members)

| # | Student Name | Roll Number | Contribution Area |
|---|---|---|---|
| 1 | _(Fill in name)_ | _(Roll No.)_ | Data pipeline & Module 1 EDA |
| 2 | _(Fill in name)_ | _(Roll No.)_ | Module 2 multimodal preprocessing |
| 3 | _(Fill in name)_ | _(Roll No.)_ | Module 3 model training & Module 4 evaluation |
| 4 | _(Fill in name)_ | _(Roll No.)_ | Module 5 Streamlit dashboard & benchmarking |
| 5 | _(Fill in name)_ | _(Roll No.)_ | Module 6 AI exploration & report compilation |

---

## Project Overview & Real-Time Architecture

This system ingests ongoing social media posts, filters social noise in pure Python without NLTK, converts text into sparse TF-IDF n-grams, classifies sentiment (`negative`, `neutral`, `positive`) with calibrated probabilities, aggregates a sliding window, raises negative-spike and emergency-keyword alerts, and visualizes live telemetry in Streamlit ([`app.py`](app.py)).

```mermaid
flowchart LR
    A["Ingestion<br/>(Live UI Text or<br/>test.csv event_time Replay)"] --> B["Filtering & Cleaning<br/>(src/preprocessing.py<br/>clean_text, negations kept)"]
    B --> C["Transformation<br/>(TfidfVectorizer<br/>11,913 unigrams+bigrams)"]
    C --> D["Modeling<br/>(LogisticRegression<br/>predict_proba)"]
    D --> E["Windowed Aggregation<br/>& Alert Engine<br/>(Last N posts + urgent kws)"]
    E --> F["Visualization<br/>(Streamlit Dashboard<br/>KPIs, Charts, Feed)"]
```

### Batch vs. Stream Processing Comparison

| Aspect | Batch Processing | Stream Processing (This System) |
|---|---|---|
| **Data unit** | Bounded dataset (e.g., all `10,098` training tweets) | Unbounded sequence of individual posts / micro-batches |
| **Execution trigger** | Scheduled / one-off (`src/module3_train.py`, `src/module4_eval.py`) | Continuous arrival (live Tab 1 input or Tab 2 event-time replay) |
| **Latency target** | Seconds to minutes (`run_all.py`: `268.61s` full rebuild) | Milliseconds per record (`1.411 ms` mean single-tweet inference) |
| **Throughput profile** | High vectorized throughput (`9,154.1 posts/s` at batch `256`) | Steady low-latency single-record (`706.8 posts/s`) |
| **State & alerting** | Static summary tables / offline metrics | Sliding window (last `10–50` posts) for rolling negative `%` & alerts |

### Core Real-Time Data Engineering Concepts Applied

- **Latency & Throughput:** Measured separately in [`src/benchmark_inference.py`](src/benchmark_inference.py) (`mean`, `p50`, `p95`, `p99`, and `posts/sec`) after `50` warm-up calls, isolating cold-start load (`1,221.37 ms`).
- **Event-Time vs. Processing-Time:** Tab 2 replays [`data/splits/test.csv`](data/splits/test.csv) chronologically by `event_time` (mapped from raw `tweet_created`, spanning `2015-02-17` to `2015-02-24` UTC) while stamping live UTC wall-clock `processing_time`.
- **Sliding Windowing:** Sidebar slider configures window size `N` (`10–50`, default `20`), dynamically recomputing rolling sentiment shares (`compute_rolling_series()`).
- **Anomaly / Spike Detection:** Escalates a **Negative Sentiment Spike Alert** when rolling negative share ≥ threshold (default `70%`, after at least `min(5, N)` posts), plus an **Urgent Keyword Flag** on word-boundary matches (`emergency`, `stranded`, `stuck`, `cancelled`, `canceled`, `crash`, `medical`, `help`, `urgent`, `unsafe`, `fire`, `smoke`, `injured`, `security`) predicted `negative`.
- **Lightweight Processing:** Keeping `clean_text()` pure Python (`0.098 ms` mean, `6.91%` of latency) and deploying a compact linear model (`397,104` bytes) avoids heavy GPU/NLP overhead.

---

## Module 1 — Exploration & Exploratory Data Analysis (EDA)

- **Script:** [`src/module1_eda.py`](src/module1_eda.py) · **Outputs:** [`outputs/m1_dataset_summary.json`](outputs/m1_dataset_summary.json), [`outputs/m1_eda_summary.json`](outputs/m1_eda_summary.json)
- **Chosen Modality:** `Textual Data` (EDA runs on the full raw dataset to document real-world noise, missingness, and duplicates before deduplicated splits).

### Dataset Metadata

| Field | Value |
|---|---|
| **Dataset Name** | Twitter US Airline Sentiment |
| **Official Source** | [Kaggle — `crowdflower/twitter-airline-sentiment`](https://www.kaggle.com/datasets/crowdflower/twitter-airline-sentiment) |
| **Download Mirror** | [satyajeetkrjha/kaggle-Twitter-US-Airline-Sentiment-](https://raw.githubusercontent.com/satyajeetkrjha/kaggle-Twitter-US-Airline-Sentiment-/master/Tweets.csv) |
| **Raw File & SHA256** | [`data/Tweets.csv`](data/Tweets.csv) (`ea94b23f41892b290dec3330bb8cf9cb6b8bc669eaae5f3a84c40f7b0de8f15e`) |
| **Domain** | Social media brand & customer-feedback monitoring (aviation / airlines) |
| **Sample Count** | `14,640` raw tweets (`15` columns) → `213` duplicates removed (`155` duplicate IDs, `213` duplicate texts) → **`14,427` unique** |
| **Stratified Splits** | `train`: `10,098` (`69.99%`) · `val`: `2,164` (`15.0%`) · `test`: `2,165` (`15.01%`) — disjoint `record_id` & `text` |
| **Event-Time Range** | Real timestamps: `2015-02-17T07:36:05+00:00` → `2015-02-24T19:53:37+00:00` (`7.51` days, `0` unparseable) |
| **Key Attributes** | `tweet_id`, `airline_sentiment`, `airline_sentiment_confidence`, `negativereason`, `airline`, `retweet_count`, `text`, `tweet_created` |

### Class Distribution & Airline Breakdown

| Sentiment | Count | Share (%) | Airline | Total | Negative % |
|---|---:|---:|---|---:|---:|
| `negative` | `9,178` | `62.69%` | United | `3,822` | `68.89%` |
| `neutral` | `3,099` | `21.17%` | US Airways | `2,913` | `77.69%` |
| `positive` | `2,363` | `16.14%` | American | `2,759` | `71.04%` |
| — | — | — | Southwest | `2,420` | `49.01%` |
| — | — | — | Delta | `2,222` | `42.98%` |
| — | — | — | Virgin America | `504` | `35.91%` |

Top reported negative reasons (`9,178` negative tweets): **Customer Service Issue** (`2,910`, `31.71%`), **Late Flight** (`1,665`, `18.14%`), **Can't Tell** (`1,190`, `12.97%`), **Cancelled Flight** (`847`, `9.23%`), and **Lost Luggage** (`724`, `7.89%`). Missingness is concentrated in sparse metadata columns (`negativereason_gold` `99.78%`, `airline_sentiment_gold` `99.73%`, `tweet_coord` `93.04%`, `user_timezone` `32.92%`, `tweet_location` `32.33%`), with `0` missing values in `text`, `airline_sentiment`, `tweet_id`, `airline`, and `tweet_created`.

### Key Text EDA Findings

- **Word Frequencies:** `129,189` cleaned tokens across `9,094` unique cleaned terms (`23` tweets become empty after cleaning). Top 10 overall: `flight` (`4,879`), `not` (`3,713`), `get` (`1,623`), `no` (`1,509`), `hour` (`1,170`), `thanks` (`1,083`), `cancel` (`1,065`), `delay` (`1,012`), `service` (`1,003`), `time` (`969`).
- **Stopword Analysis:** `113,091 / 238,739` raw tokens (`47.37%`) are standard English stopwords; `5,418` negation stopwords (`not`, `no`, `nor`, etc.) are intentionally kept in `MODEL_STOPWORDS`, and `6,066` total negation tokens (`2.54%`, including non-stopwords such as `never`, `nothing`, `without`) are preserved.
- **Length Distributions:** Raw character length median `114.0` (mean `103.82`, P95 `144.0`, max `186`); raw whitespace words median `19.0` (mean `17.65`, P95 `27.0`, max `36`); cleaned tokens median `9.0` (mean `8.82`, P95 `15.0`, max `21`). Negative tweets are notably longer (`113.95` chars / `9.91` cleaned tokens) than neutral (`87.36` / `6.91`) or positive (`86.08` / `7.12`).
- **Social Artifacts:** `100.0%` contain `@mentions` (`16,507`), `28.56%` digits, `16.22%` hashtags, `8.01%` URLs, and `5.71%` non-ASCII characters (`1,762` occurrences).
- **Known Upstream Quirks:** Crowdflower anonymized `"Late Flightr"` (`159` raw tweets) and tagged tweet `570232676491202561` as `Delta` despite mentioning `@JetBlue`.

### Module 1 Charts

- [Class, Airline, Negative Reason & Event-Time Overview (`m1_class_dist.png`)](outputs/m1_class_dist.png)
- [Word Frequency Extraction (`m1_word_freq.png`)](outputs/m1_word_freq.png)
- [Stopword Identification & Negation Preservation (`m1_stopwords.png`)](outputs/m1_stopwords.png)
- [Tweet Length Distributions (`m1_length_dist.png`)](outputs/m1_length_dist.png)

![Module 1 Class Distribution](outputs/m1_class_dist.png)
![Module 1 Word Frequencies](outputs/m1_word_freq.png)
![Module 1 Stopwords](outputs/m1_stopwords.png)
![Module 1 Length Distributions](outputs/m1_length_dist.png)

---

## Module 2 — Preprocessing Data for All Four Modalities

- **Script:** [`src/module2_all_modalities.py`](src/module2_all_modalities.py) · **Outputs:** [`outputs/m2_summary.json`](outputs/m2_summary.json), [`outputs/m2_text_demo.json`](outputs/m2_text_demo.json)
- **Provenance:** Text uses real tweets from [`data/splits/train.csv`](data/splits/train.csv). Image, Audio, and ECG use deterministic offline synthetic benchmark files in [`data/samples/`](data/samples/) (`RANDOM_STATE=42`) so all 4 modalities run 100% offline with measurable reference PSNR/SNR.

| Modality | Source Asset | Techniques Implemented (≥ 2 Required) | Key Parameters & Quantitative Results | Output Artifact |
|---|---|---|---|---|
| **Textual** | `data/splits/train.csv` (5 demos + full corpus) | (1) Lowercasing, HTML unescape, URL/`@mention`/hashtag cleaning, word-boundary contractions; (2) Punctuation/digit/emoji/stopword removal (`MODEL_STOPWORDS`); (3) Tokenization + rule-based lemmatization; (4) TF-IDF vectorization | Corpus TF-IDF `[10098, 11913]`, `117,171` non-zeros (`99.9026%` sparse); 5-sample matrix `[5, 93]`, `95` non-zeros (`79.57%` sparse) | [`outputs/m2_text_demo.json`](outputs/m2_text_demo.json) |
| **Image** | `data/samples/sample_image.png` (`256×256×3`) | (1) Resize `128×128` & normalize `[0, 1]`; (2) Grayscale conversion; (3) Gaussian (`5×5`, `σ=1.2`) & Median (`3×3`) denoising; (4) Flip + `+12°` rotation + `+0.20` brightness augmentations | Noisy MSE `0.003361` (PSNR `24.73 dB`) → Gaussian `28.34 dB` → Median **`32.09 dB`** (grayscale noise variance reduced **`85.31%`**) | [`outputs/m2_image_preprocessing.png`](outputs/m2_image_preprocessing.png) |
| **Audio** | `data/samples/sample_audio.wav` (`44.1 kHz`, stereo, `3.0 s`) | (1) Stereo→mono & resample `16 kHz`; (2) `100–2500 Hz` 4th-order Butterworth bandpass (before trim to avoid boundary transients); (3) Silence trim + `2.0 s` slice; (4) Log-Mel Spectrogram & `13` MFCCs | `48,000 → 34,816` trimmed samples (`-27.47%`); silence-floor SNR `24.4 → 29.85 dB` (**`+5.45 dB`**); Mel `[64, 63]`; MFCC `[13, 63]` | [`outputs/m2_audio_preprocessing.png`](outputs/m2_audio_preprocessing.png) |
| **ECG Signal** | `data/samples/sample_ecg.csv` (`250 Hz`, `10.0 s`, `2,500` pts) | (1) Bandpass `0.5–40 Hz` + `50 Hz` notch (`Q=30`); (2) Z-score normalization; (3) Moving-average smoothing (`k=3`); (4) Fixed `2.0 s` windows (`500` pts, `50%` overlap) | DC-removed AC SNR `-2.11 → 13.31 dB` (**`+15.42 dB`**; uncentered raw `-1.49 dB`); z-score `μ=0.0, σ=1.0`; smoothing z-SNR `13.39 → 13.58 dB` (`+0.19 dB`); **`[9, 500]`** windows | [`outputs/m2_ecg_preprocessing.png`](outputs/m2_ecg_preprocessing.png) |

### Text Preprocessing Trace Excerpt (from [`outputs/m2_text_demo.json`](outputs/m2_text_demo.json))

```json
{
  "record_id": "568076483664568320",
  "label": "negative",
  "step1_raw": "@USAirways flight is delayed 5 hours. No reason given. Sure love flying with your airline. #whatajoke",
  "step3b_removed_stopwords": ["is", "with", "your"],
  "step4_cleaned_text": "flight delay hour no reason given sure love fly airline whatajoke",
  "step5_tfidf": {
    "vector_length": 11913,
    "nonzero_features": 17,
    "top_weighted_terms": [
      {"term": "sure love", "tfidf_weight": 0.3765},
      {"term": "love fly", "tfidf_weight": 0.3129},
      {"term": "no reason", "tfidf_weight": 0.3049}
    ]
  }
}
```

![Module 2 Image Preprocessing](outputs/m2_image_preprocessing.png)
![Module 2 Audio Preprocessing](outputs/m2_audio_preprocessing.png)
![Module 2 ECG Preprocessing](outputs/m2_ecg_preprocessing.png)

---

## Module 3 — Feature Extraction & Model Building (Option A: ML)

- **Script:** [`src/module3_train.py`](src/module3_train.py) · **Outputs:** [`models/sentiment_pipeline.joblib`](models/sentiment_pipeline.joblib) (`397,104` bytes, pure sklearn `Pipeline`, zero custom callables), [`models/model_metadata.json`](models/model_metadata.json), [`outputs/m3_model_comparison.json`](outputs/m3_model_comparison.json)
- **Leakage Control:** Trained strictly on `train.csv` (`10,098` rows) and selected on `val.csv` (`2,164` rows); `test.csv` is never imported or read.
- **TF-IDF Settings:** `ngram_range=(1, 2)`, `max_features=15000`, `min_df=2`, `sublinear_tf=True` → **`11,913` features**.
- **Selection Criterion:** Equal-weighted average of validation accuracy and macro-F1 among calibrated `LogisticRegression` candidates (tie-breakers: macro-F1, lower log-loss). On `sklearn 1.10.0`, `alpha=0.5` equals `C=2.0` (on `sklearn 1.5.1`, `src/module3_train.py` passes `C=2.0`).

### Candidate Comparison Table (`val.csv`, `n = 2,164`)

| Candidate | Deployable? | Key Hyperparams | Fit Time (s) | Train Acc | Val Acc | Macro-F1 | Weighted-F1 | Log-Loss | Composite Score |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`logreg_c2_default` (selected)** | **Yes** | `alpha=0.5`, `class_weight=None` | **`6.2314`** | `0.9273` | **`0.7888`** | `0.7089` | **`0.7779`** | **`0.5288`** | **`0.7488`** |
| `logreg_c1_balanced` | Yes | `alpha=1.0`, `class_weight="balanced"` | `2.2482` | `0.8977` | `0.7703` | **`0.7177`** | `0.7744` | `0.5847` | `0.7440` |
| `logreg_c1_default` | Yes | `alpha=1.0`, `class_weight=None` | `5.2776` | `0.8876` | `0.7870` | `0.7005` | `0.7730` | `0.5417` | `0.7437` |
| `linear_svc_ref` | No (no proba) | `C=1.0`, `dual="auto"` | `0.5821` | `0.9760` | `0.7851` | `0.7111` | `0.7766` | — | `0.7481` |
| `decision_tree_ref` | No (benchmark) | `max_depth=30` | `1.2239` | `0.8075` | `0.6742` | `0.6289` | `0.6895` | `3.8452` | `0.6515` |

_(Separate final refit of `logreg_c2_default` saved to `models/sentiment_pipeline.joblib` completed in `4.011s` per [`models/model_metadata.json`](models/model_metadata.json).)_

### Top 10 Positive-Weight TF-IDF N-Grams per Class

| Class | Top 10 Learned Terms (Coefficient) |
|---|---|
| `negative` | `not` (`+5.61`), `hour` (`+5.27`), `no` (`+4.09`), `delay` (`+3.93`), `bad` (`+3.67`), `hrs` (`+3.53`), `hold` (`+3.52`), `bag` (`+3.29`), `customer` (`+2.97`), `nothing` (`+2.96`) |
| `neutral` | `hi` (`+2.07`), `carry` (`+1.85`), `mexico` (`+1.77`), `discount` (`+1.69`), `apply` (`+1.67`), `possible` (`+1.61`), `chance` (`+1.53`), `destinationdragon` (`+1.51`), `question` (`+1.50`), `not delay` (`+1.50`) |
| `positive` | `thanks` (`+5.71`), `thank` (`+5.24`), `great` (`+4.96`), `love` (`+4.11`), `awesome` (`+4.03`), `not wait` (`+3.34`), `amaz` (`+3.27`), `good` (`+2.71`), `kudo` (`+2.65`), `wonderful` (`+2.64`) |

### Module 3 Short Note (Verbatim — Exactly 7 Lines)

```text
We extracted TF-IDF unigram and bigram features (max 15,000, min_df=2, sublinear_tf=True) producing 11,913 terms from cleaned tweets.
Text cleaning ran outside the serialized pipeline via src/preprocessing.py while preserving negations so phrases like 'not good' remain distinct.
TF-IDF helps learning by downweighting ubiquitous words and amplifying discriminative cues such as 'delay', 'thanks', 'cancel', and negation bigrams.
We trained a lightweight Logistic Regression classifier (alpha=0.5, class_weight=default) alongside LinearSVC and Decision Tree benchmarks.
Selected via an equal accuracy/macro-F1 validation criterion, the candidate fit in 6.231s on 10,098 tweets with calibrated probabilities.
On the 2,164-tweet validation split, it achieved 78.88% accuracy, 70.89% macro-F1, and 0.5288 log-loss.
Its compact linear design delivers low-latency CPU inference and strong interpretability while keeping the unseen test set untouched for Module 4.
```

---

## Module 4 — Model Evaluation & Performance Analysis

- **Script:** [`src/module4_eval.py`](src/module4_eval.py) · **Outputs:** [`outputs/m4_metrics.json`](outputs/m4_metrics.json), [`outputs/m4_confusion_matrix.png`](outputs/m4_confusion_matrix.png), [`outputs/m4_learning_curve.png`](outputs/m4_learning_curve.png), [`outputs/m4_unseen_samples.csv`](outputs/m4_unseen_samples.csv)

### Overall Classification Metrics Across Splits

| Split | Samples | Accuracy | Macro Precision | Macro Recall | Macro-F1 | Weighted-F1 | Log-Loss |
|---|---:|---:|---:|---:|---:|---:|---:|
| `train.csv` | `10,098` | `0.9273` | `0.9307` | `0.8838` | `0.9050` | `0.9258` | `0.3063` |
| `val.csv` | `2,164` | `0.7888` | `0.7529` | `0.6812` | `0.7089` | `0.7779` | `0.5288` |
| **`test.csv` (unseen)** | **`2,165`** | **`0.7912`** | **`0.7592`** | **`0.6856`** | **`0.7143`** | **`0.7811`** | **`0.5241`** |

- **Per-Class Test Performance (`n = 2,165`):** `negative` P=`0.8223`, R=`0.9303`, F1=`0.8730` (`1,363`) · `neutral` P=`0.6417`, R=`0.5044`, F1=`0.5648` (`458`) · `positive` P=`0.8137`, R=`0.6221`, F1=`0.7051` (`344`).
- **Generalization Gap (`val - test`):** Accuracy **`-0.0024`**, Macro-F1 **`-0.0054`** — confirms hyperparameter selection did not overfit `val.csv`.

### Fit Diagnosis (5-Fold Stratified Learning Curve)

- **Diagnosis:** **`mild_overfitting`**
- **Evidence:** Single-split `train - val` accuracy gap is **`13.85 pts`** (`92.73%` vs `78.88%`; log-loss gap `0.2225`); 5-fold CV final gap is **`14.12 pts`** (`92.82%` vs `78.71%`). CV validation accuracy climbed from `0.7187` (`807` tweets) to **`0.7871`** (`8,078` tweets), improving **`+1.30 pts`** in the second half (`3,923 → 8,078`+), indicating mild variance typical of high-dimensional linear TF-IDF models alongside strong generalization.

![Module 4 Confusion Matrix](outputs/m4_confusion_matrix.png)
![Module 4 Learning Curve](outputs/m4_learning_curve.png)

### Error Analysis Summary (`452 / 2,165` Test Errors = `20.88%`)

Mean confidence is **`0.8222`** on correct predictions vs **`0.6356`** on errors. Confusion breakdown:
`neutral → negative`: **`196` (`43.36%`)** · `positive → negative`: `78` (`17.26%`) · `negative → neutral`: `77` (`17.04%`) · `positive → neutral`: `52` (`11.50%`) · `neutral → positive`: `31` (`6.86%`) · `negative → positive`: `18` (`3.98%`).

### 20-Tweet Unseen Test Diagnostic Slice ([`outputs/m4_unseen_samples.csv`](outputs/m4_unseen_samples.csv) — `15` Correct, `5` Errors)

| Tweet ID | Airline | Actual | Pred | Conf | OK? | Error / Confidence Note |
|---|---|---|---|---:|:---:|---|
| `569232560330555393` | United | `negative` | `neutral` | `0.5364` | No | Neutral/negative boundary ambiguity (complaint phrased politely) |
| `568440930593697792` | Southwest | `neutral` | `negative` | `0.9598` | No | Negation wording (`"no"`, `"lack of status"`) with mixed cues |
| `568808165636214784` | Southwest | `neutral` | `positive` | `0.5154` | No | Borderline neutral vs positive (`"Thanks!"` + question, margin `0.06`) |
| `569590013278756865` | American | `positive` | `negative` | `0.4698` | No | Borderline positive vs negative (ironic `#NoCharge #Ever`, margin `0.06`) |
| `568425343452721152` | Southwest | `positive` | `neutral` | `0.6571` | No | Polite/positive phrasing overlapped with neutral (emoji stripped) |
| `567865044580638720` | US Airways | `negative` | `negative` | `0.9877` | Yes | High-confidence correct prediction |
| `568917869762904066` | Delta | `negative` | `negative` | `0.6570` | Yes | Correct prediction (moderate confidence) |
| `567865703765798912` | US Airways | `negative` | `negative` | `0.9991` | Yes | High-confidence correct prediction |
| `568861835568369664` | Delta | `negative` | `negative` | `0.9571` | Yes | High-confidence correct prediction |
| `569254020457635840` | Southwest | `negative` | `negative` | `0.6707` | Yes | Correct prediction (moderate confidence) |
| `569616934225846273` | American | `negative` | `negative` | `0.9865` | Yes | High-confidence correct prediction |
| `568085308727808000` | Southwest | `negative` | `negative` | `0.6632` | Yes | Correct prediction (moderate confidence) |
| `568838020041809920` | Virgin America | `neutral` | `neutral` | `0.5665` | Yes | Correct prediction (moderate confidence) |
| `568888508703752194` | Southwest | `neutral` | `neutral` | `0.4892` | Yes | Correct but narrow class margin |
| `568751647809273856` | Delta | `neutral` | `neutral` | `0.5352` | Yes | Correct prediction (moderate confidence) |
| `569939932191559680` | Delta | `neutral` | `neutral` | `0.5616` | Yes | Correct prediction (moderate confidence) |
| `569305409925873664` | Delta | `positive` | `positive` | `0.5318` | Yes | Correct prediction (moderate confidence) |
| `567783802492420096` | Southwest | `positive` | `positive` | `0.7663` | Yes | Correct prediction (moderate confidence) |
| `568621100914991104` | United | `positive` | `positive` | `0.9670` | Yes | High-confidence correct prediction |
| `569634364780351488` | US Airways | `positive` | `positive` | `0.7104` | Yes | Correct prediction (moderate confidence) |

---

## Module 5 — Deployment, Benchmarking & Real-Time Dashboard

- **Files:** [`app.py`](app.py) (Streamlit 3-tab web app), [`src/benchmark_inference.py`](src/benchmark_inference.py) · **Output:** [`outputs/m5_latency_benchmark.json`](outputs/m5_latency_benchmark.json)
- **Deployment Tabs:** **Tab 1** (Live Single-Text Analyzer with 6 quick presets, probability bars, step-by-step cleaning expander, emergency flag, latency breakdown, session history) · **Tab 2** (Simulated Real-Time Stream replaying `test.csv` by `event_time` with `Start`/`Pause`/`Step`/`Reset`, live KPIs, rolling sentiment share chart synced to slider, cumulative bar chart, latency trace, alert banners, latest-15 feed) · **Tab 3** (Model Insights, micro-batch benchmark table/chart, Module 1/4/6 gallery).

### 6-Stage Real-Time Data Flow

1. **Ingestion:** User text input (Tab 1) or event-time replay from `data/splits/test.csv` sorted by `event_time` (mapped from raw `tweet_created`, Tab 2).
2. **Filtering & Cleaning:** `src.preprocessing.clean_text()` strips URLs, `@mentions`, punctuation, and non-negation stopwords, expands contractions (including curly apostrophes), and applies rule-based lemmatization.
3. **Transformation:** Serialized `TfidfVectorizer` transforms cleaned text into a sparse `11,913`-feature unigram/bigram vector.
4. **Classification:** Serialized `LogisticRegression` computes calibrated probabilities for `negative`, `neutral`, and `positive`.
5. **Windowed Aggregation & Alerting:** Sliding window over the last `N` posts tracks rolling negative sentiment `%` and checks word-boundary urgent keywords to trigger spike/emergency banners.
6. **Visualization:** Streamlit UI renders badges, probability bars, latency trace (ms), throughput (posts/sec), event-time vs processing-time feed, and Module 1/4/6 insights.

### Headless Latency & Throughput Benchmark (Python `3.12.16`, `sklearn 1.10.0`, `50` Warm-Up Calls)

**Cold-start `joblib.load()`:** **`1,221.37 ms`** (cached once via `@st.cache_resource`).

| Single-Record Stage (`500` Unseen Test Tweets) | Min (ms) | Mean (ms) | P50 (ms) | P95 (ms) | P99 (ms) | Max (ms) | Share |
|---|---:|---:|---:|---:|---:|---:|---:|
| `clean_text()` | `0.0263` | `0.0975` | `0.0947` | `0.1724` | `0.2988` | `0.7309` | `6.91%` |
| `predict_proba()` | `1.0756` | `1.3140` | `1.2256` | `1.8274` | `2.7668` | `2.9903` | `93.09%` |
| **Total End-to-End** | **`1.1095`** | **`1.4115`** | **`1.3192`** | **`1.9240`** | **`2.8589`** | **`3.0995`** | **`100%`** |

Single-record wall time: `0.7074s` → **`706.8 posts/sec`**.

| Micro-Batch Size | Repeats | Mean Batch (ms) | P95 Batch (ms) | Mean / Record (ms) | Throughput (posts/sec) |
|---:|---:|---:|---:|---:|---:|
| `1` | `200` | `1.7099` | `3.6160` | `1.7099` | `584.8` |
| `16` | `60` | `3.0217` | `3.5333` | `0.1889` | `5,295.0` |
| `64` | `30` | `9.3218` | `13.8515` | `0.1457` | `6,865.7` |
| **`256`** | `15` | `27.9656` | `33.4158` | **`0.1092`** | **`9,154.1`** |

### Module 5 Deployment Analysis (Verbatim — Exactly 7 Lines)

```text
Deployed as a Streamlit web app and live dashboard (app.py) with @st.cache_resource, cold-start model loading takes 1221.4 ms once per server process.
Over 500 unseen test tweets (after 50 warm-up calls), single-record end-to-end latency averages 1.411 ms (p50=1.319 ms, p95=1.924 ms, p99=2.859 ms).
Steady-state streaming throughput reaches 707 posts/sec per single tweet and scales to 9,154 posts/sec at batch size 256 via vectorized TF-IDF.
Pure-Python text cleaning accounts for 6.9% of per-tweet latency, keeping end-to-end processing well below interactive human perception thresholds.
Model predictions are deterministic and stable in real time, with calibrated probabilities driving confidence bars, sliding-window negative-% charts, and alert banners.
Measured lag during live simulation comes intentionally from the UI sleep pacing and Streamlit's full-script rerun cycle rather than model inference itself.
Key deployment challenges include matching sklearn/Python versions for joblib loading, handling empty/emoji-only inputs gracefully, and migrating to FastAPI + Kafka for multi-user scale.
```

---

## Module 6 — AI Exploration Experiments

- **Script:** [`src/module6_experiments.py`](src/module6_experiments.py) · **Outputs:** [`outputs/m6_exp1_unexpected.csv`](outputs/m6_exp1_unexpected.csv), [`outputs/m6_exp2_realworld.csv`](outputs/m6_exp2_realworld.csv), [`outputs/m6_exp3_perturbations.csv`](outputs/m6_exp3_perturbations.csv), [`outputs/m6_perturbation_shifts.png`](outputs/m6_perturbation_shifts.png), [`outputs/m6_summary.json`](outputs/m6_summary.json)

### Experiment 1 — Unexpected / Out-of-Distribution Inputs (`6 / 15` = `40.0%` Matched Intuition)

| Category | Matched / Total | Key Observation |
|---|---:|---|
| Double Negation | `0 / 2` | Linear bag-of-words cannot compose long-range negation scope (`"wouldn't say ... bad"` → `negative` `0.9683`). |
| Emoji-Only | `0 / 2` | Non-ASCII stripped → empty vector → **fitted intercept baseline** (`neg=0.3576`, `neu=0.5127`, `pos=0.1297`). |
| Mixed Sentiment | `0 / 2` | Competing positive/negative tokens sum globally with no aspect separation (`negative` `0.7697` / `0.5493`). |
| Unrelated Domain | `1 / 4` | OOD words collide with airline TF-IDF (`"make"`, `"sauce"` → `negative`; `"run"`, `"win"` → `positive`; `"error"`, `"connection"` → `negative`). |
| Sarcasm | `3 / 3` | Matched `negative` **via negative complaint cues/bigrams** (`delay`, `nothing`, `lose`, `suitcase`), **not** irony detection. |
| Gibberish | `1 / 1` | `4/4` OOV tokens → fitted intercept baseline (`neutral`, `0.5127`). |
| Punctuation-Only | `1 / 1` | All characters stripped → fitted intercept baseline (`neutral`, `0.5127`). |

### Experiment 2 — Real-World Everyday Student Inputs (`10 / 15` = `66.67%`, Macro-F1 `0.6627`)

- **Accuracy vs. Held-Out Airline Test Set:** `66.67%` vs **`79.12%`** (**delta `-12.45 pts`**; macro-F1 `0.6627` vs `0.7143`, delta `-0.0516`).
- **By Domain (3 sentences each):** Weather `3/3` (`100.0%`), Apps `2/3` (`66.67%`), College `2/3` (`66.67%`), Food `2/3` (`66.67%`), Travel `1/3` (`33.33%`).
- **Domain Shift Note:** With `n = 15`, each sentence shifts accuracy by `6.7 pts`. Airline-specific negative associations (`'not'`, `'hour'`, `'no'`, `'delay'`, `'bad'`, plus neutral/positive words like `'clean'` `+1.08` and `'feel'` `+1.68` skewing negative) caused all `5` errors (`2` neutral→negative, `3` positive→negative).

| Domain | True | Pred | Conf | Correct? | Sentence |
|---|---|---|---:|:---:|---|
| College | `negative` | `negative` | `0.6495` | Yes | The lab computers kept crashing right before our deadline submission. |
| Food | `negative` | `negative` | `0.5753` | Yes | The canteen pasta was cold, overly salty, and completely tasteless. |
| Apps | `negative` | `negative` | `0.8806` | Yes | This banking app freezes every time I try to complete a transfer. |
| Weather | `negative` | `negative` | `0.7086` | Yes | Heavy traffic and flooding ruined my entire evening commute. |
| Travel | `negative` | `negative` | `0.8332` | Yes | The metro broke down mid-route and left everyone waiting for 40 minutes. |
| College | `neutral` | `neutral` | `0.4875` | Yes | Our data structures exam is scheduled for Friday at 9 AM in Hall B. |
| Food | `neutral` | `negative` | `0.4124` | No | The cafe opens at 8 AM and serves sandwiches, coffee, and tea. |
| Apps | `neutral` | `neutral` | `0.4967` | Yes | Version 2.4 of the calendar app adds a dark theme option in settings. |
| Weather | `neutral` | `neutral` | `0.7007` | Yes | The forecast expects partly cloudy skies and 24 degrees tomorrow. |
| Travel | `neutral` | `negative` | `0.6536` | No | Platform 3 handles trains heading toward the central station. |
| College | `positive` | `negative` | `0.5720` | No | Our professor explained dynamic programming clearly with awesome examples! |
| Food | `positive` | `positive` | `0.8545` | Yes | Freshly baked sourdough pizza and great service at the new corner spot! |
| Apps | `positive` | `negative` | `0.6709` | No | Love how fast and clean the updated note-taking app feels now. |
| Weather | `positive` | `positive` | `0.7716` | Yes | Cool breeze and sunny weather made our morning walk super pleasant. |
| Travel | `positive` | `negative` | `0.4528` | No | The express bus arrived early and the whole trip was smooth and comfortable. |

### Experiment 3 — Controlled Single-Condition Perturbations (`10` Base Posts × `4` Conditions = `40` Pairs)

| Condition | Pairs | Label Flips | Exact `0.0` Shifts | Mean Max `\|ΔP\|` | Peak Max `\|ΔP\|` | Mechanism |
|---|---:|---:|---:|---:|---:|---|
| `emojis` | `10` | `0 / 10` | **`10 / 10`** | `0.0000` | `0.0000` | Non-ASCII emojis stripped before TF-IDF — invisible to model. |
| `all_caps` | `10` | `0 / 10` | **`10 / 10`** | `0.0000` | `0.0000` | Lowercasing maps ALL CAPS identically to mixed case. |
| `slang` | `10` | **`1 / 10`** | `2 / 10` | `0.1377` | `0.5073` | Vocabulary replacement + unintended cue tokens (e.g., `#9`: `'comfortable'` dropped, `'no'` in `'no cap'` + `'fire'`/`'fr'` flipped `pos → neg`, `+0.5073` neg / `-0.4995` pos). |
| `typos_stretching` | `10` | **`5 / 10`** | `0 / 10` | **`0.3188`** | **`0.5663`** | OOV/rare word loss breaks unigram & bigram matches (e.g., `#1` `neg → neu` `-0.5663`, `#4` `pos → neg` `-0.5539`, `#7` `neu → neg` `-0.5557`). |

Full 40-row breakdown: [`outputs/m6_exp3_perturbations.csv`](outputs/m6_exp3_perturbations.csv).

![Module 6 Controlled Perturbation Shifts](outputs/m6_perturbation_shifts.png)

### Concrete Improvement Roadmap

1. **Map emojis & emoticons to sentiment tokens** (e.g., `😡 → emoji_angry`, `❤️ → emoji_love`) before stripping non-ASCII characters so emoji polarity reaches the classifier.
2. **Add character n-grams (`ngram_range=(3, 5)`)** alongside word n-grams to recover subword cues for typos, stretched spellings (`"terrrible"`, `"fliiight"`), and rare slang.
3. **Fine-tune a compact pretrained transformer** (e.g., `cardiffnlp/twitter-roberta-base-sentiment-latest`) for pragmatic sarcasm, double negation, aspect-level mixed sentiment, and cross-domain robustness.
4. **Production scaling:** Serve inference behind **FastAPI** + **Kafka** rather than Streamlit script reruns when scaling to concurrent multi-user traffic.
