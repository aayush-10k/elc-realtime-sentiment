"""Central configuration for the ELC Real-Time Social Media Sentiment Analyzer."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Data paths
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_PATH = DATA_DIR / "Tweets.csv"
FALLBACK_DATA_PATH = DATA_DIR / "tweet_eval_sentiment.csv"
METADATA_PATH = DATA_DIR / "dataset_metadata.json"

SPLITS_DIR = DATA_DIR / "splits"
TRAIN_PATH = SPLITS_DIR / "train.csv"
VAL_PATH = SPLITS_DIR / "val.csv"
TEST_PATH = SPLITS_DIR / "test.csv"

SAMPLES_DIR = DATA_DIR / "samples"
SAMPLE_IMAGE_PATH = SAMPLES_DIR / "sample_image.png"
SAMPLE_IMAGE_REF_PATH = SAMPLES_DIR / "sample_image_clean_ref.png"
SAMPLE_AUDIO_PATH = SAMPLES_DIR / "sample_audio.wav"
SAMPLE_ECG_PATH = SAMPLES_DIR / "sample_ecg.csv"

# Model and output paths
MODELS_DIR = PROJECT_ROOT / "models"
MODEL_PATH = MODELS_DIR / "sentiment_pipeline.joblib"
MODEL_META_PATH = MODELS_DIR / "model_metadata.json"

OUTPUTS_DIR = PROJECT_ROOT / "outputs"

# Reproducibility & split ratios (70% train / 15% val / 15% unseen test)
RANDOM_STATE = 42
VAL_SIZE = 0.15
TEST_SIZE = 0.15

# Label schema
LABEL_ORDER = ["negative", "neutral", "positive"]
LABEL_TO_ID = {label: idx for idx, label in enumerate(LABEL_ORDER)}

# Real-time dashboard defaults (Module 5)
DEFAULT_WINDOW_SIZE = 20
DEFAULT_NEG_ALERT_THRESHOLD = 0.70
EMERGENCY_KEYWORDS = (
    "emergency",
    "stranded",
    "stuck",
    "cancelled",
    "canceled",
    "crash",
    "medical",
    "help",
    "urgent",
    "unsafe",
    "fire",
    "smoke",
    "injured",
    "security",
)

# Official dataset references
PRIMARY_DATASET_INFO = {
    "name": "Twitter US Airline Sentiment",
    "official_source_url": "https://www.kaggle.com/datasets/crowdflower/twitter-airline-sentiment",
    "modality": "Textual Data",
    "domain": "Social media brand & customer-feedback monitoring (aviation / airlines)",
}
PRIMARY_DOWNLOAD_URLS = (
    "https://raw.githubusercontent.com/kolaveridi/kaggle-Twitter-US-Airline-Sentiment-/master/Tweets.csv",
    "https://raw.githubusercontent.com/satyajeetkrjha/kaggle-Twitter-US-Airline-Sentiment-/master/Tweets.csv",
)
FALLBACK_DATASET_INFO = {
    "name": "TweetEval — Sentiment (cardiffnlp/tweet_eval)",
    "official_source_url": "https://huggingface.co/datasets/cardiffnlp/tweet_eval",
    "modality": "Textual Data",
    "domain": "General social media sentiment monitoring",
}


def ensure_dirs() -> None:
    """Create all project directories if they do not exist."""
    for path in (DATA_DIR, SPLITS_DIR, SAMPLES_DIR, MODELS_DIR, OUTPUTS_DIR):
        path.mkdir(parents=True, exist_ok=True)
