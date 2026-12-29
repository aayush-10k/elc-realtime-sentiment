"""Shared pure-Python text preprocessing (single source of truth).

Intentionally avoids NLTK so the project runs 100% offline with zero external
corpus downloads on any machine.
"""

from __future__ import annotations

import html
import math
import re
from typing import Dict, List

# Regex patterns compiled once for fast real-time inference
URL_RE = re.compile(r"https?://\S+|www\.\S+", flags=re.IGNORECASE)
MENTION_RE = re.compile(r"@\w+")
HASHTAG_RE = re.compile(r"#(\w+)")
DIGIT_RE = re.compile(r"\b\d+\b")
NON_ASCII_RE = re.compile(r"[^\x00-\x7F]")
ALPHA_TOKEN_RE = re.compile(r"[a-z']+")
MULTI_SPACE_RE = re.compile(r"\s+")
APOSTROPHE_RE = re.compile(r"[\u2018\u2019\u02bc\u2032]")

# Word-boundary contraction expansions (applied before stripping punctuation;
# prevents corrupting single-quoted words like 'request' or terms like C'mon/A'dam)
CONTRACTIONS: Dict[str, str] = {
    r"\bain't\b": "is not",
    r"\bcan't\b": "can not",
    r"\bwon't\b": "will not",
    r"\bshan't\b": "shall not",
    r"([a-z])n't\b": r"\1 not",
    r"([a-z])'re\b": r"\1 are",
    r"([a-z])'ve\b": r"\1 have",
    r"([a-z])'ll\b": r"\1 will",
    r"([a-z])'m\b": r"\1 am",
    r"([a-z])'d\b": r"\1 would",
}

# Standard English stopword list (used for Module 1 EDA stopword reporting)
STOPWORDS = frozenset(
    {
        "a", "about", "above", "after", "again", "against", "all", "am", "an",
        "and", "any", "are", "aren", "arent", "as", "at", "be", "because",
        "been", "before", "being", "below", "between", "both", "but", "by",
        "can", "cannot", "cant", "could", "couldn", "couldnt", "did", "didn",
        "do", "does", "doesn", "doesnt", "doing", "don", "dont",
        "down", "during", "each", "few", "for", "from", "further", "had",
        "hadn", "hadnt", "has", "hasn", "hasnt", "have", "haven", "havent",
        "having", "he", "her", "here", "hers", "herself", "him", "himself",
        "his", "how", "i", "if", "in", "into", "is", "isn", "isnt", "it",
        "its", "itself", "just", "ll", "m", "ma", "me", "mightn", "more",
        "most", "mustn", "my", "myself", "needn", "no", "nor", "not", "now",
        "o", "of", "off", "on", "once", "only", "or", "other", "our", "ours",
        "ourselves", "out", "over", "own", "re", "s", "same", "shan", "she",
        "should", "shouldn", "shouldnt", "so", "some", "such", "t", "than",
        "that", "the", "their", "theirs", "them", "themselves", "then", "there",
        "these", "they", "this", "those", "through", "to", "too", "under",
        "until", "up", "ve", "very", "was", "wasn", "wasnt", "we", "were",
        "weren", "werent", "what", "when", "where", "which", "while", "who",
        "whom", "why", "will", "with", "won", "wont", "would", "wouldn",
        "wouldnt", "y", "you", "your", "yours", "yourself", "yourselves",
    }
)

# Negations are preserved in model cleaning so "not good" != "good"
NEGATION_WORDS = frozenset(
    {
        "no", "not", "nor", "never", "neither", "none", "nobody", "nothing",
        "nowhere", "without", "cannot", "cant", "wont", "dont", "doesnt",
        "didnt", "isnt", "arent", "wasnt", "werent", "havent", "hasnt",
        "hadnt", "wouldnt", "shouldnt", "couldnt",
    }
)

MODEL_STOPWORDS = STOPWORDS - NEGATION_WORDS

# Domain-safe irregular lemma map + protected words that suffix rules must not alter
IRREGULAR_LEMMAS: Dict[str, str] = {
    "better": "good",
    "best": "good",
    "worse": "bad",
    "worst": "bad",
    "flies": "fly",
    "flying": "fly",
    "flew": "fly",
    "flown": "fly",
    "canceled": "cancel",
    "cancelled": "cancel",
    "canceling": "cancel",
    "cancelling": "cancel",
    "delayed": "delay",
    "delays": "delay",
    "delaying": "delay",
    "added": "add",
    "adding": "add",
    "adds": "add",
    "cared": "care",
    "caring": "care",
    "coming": "come",
    "faced": "face",
    "facing": "face",
    "hired": "hire",
    "hiring": "hire",
    "hoped": "hope",
    "hoping": "hope",
    "noted": "note",
    "noting": "note",
    "themed": "theme",
    "bags": "bag",
    "tried": "try",
    "trying": "try",
    "went": "go",
    "gone": "go",
    "going": "go",
    "made": "make",
    "making": "make",
    "took": "take",
    "taking": "take",
    "got": "get",
    "getting": "get",
    "paid": "pay",
    "paying": "pay",
    "said": "say",
    "told": "tell",
    "lost": "lose",
    "losing": "lose",
    "left": "leave",
    "leaving": "leave",
    "children": "child",
    "people": "person",
    "hours": "hour",
    "minutes": "minute",
    "days": "day",
    "flights": "flight",
    "airlines": "airline",
    "tickets": "ticket",
    "seats": "seat",
}

PROTECTED_WORDS = frozenset(
    {
        "airline", "already", "always", "anything", "away", "bed", "boeing", "bring",
        "bus", "business", "canned", "class", "customer", "during", "evening", "ever",
        "everything", "experience", "express", "fast", "feed", "first", "gas",
        "glass", "good", "great", "guess", "has", "his", "inconvenience",
        "indeed", "inside", "issue", "its", "king", "last", "late", "less",
        "line", "long", "loss", "make", "mass", "mess", "miss", "morning",
        "need", "never", "news", "next", "nice", "nothing", "pass", "please",
        "plus", "possible", "press", "process", "progress", "promise", "red",
        "response", "ring", "seat", "seed", "series", "service", "side", "sing",
        "something", "speed", "spring", "status", "stress", "success", "terrible",
        "thanks", "thing", "this", "thus", "time", "today", "united", "unless",
        "update", "us", "was", "willing", "yes", "yet",
    }
)


_CONTRACTION_PATTERNS = tuple(
    (re.compile(pattern), replacement) for pattern, replacement in CONTRACTIONS.items()
)


def _expand_contractions(text: str) -> str:
    text = APOSTROPHE_RE.sub("'", text)
    for pattern, replacement in _CONTRACTION_PATTERNS:
        text = pattern.sub(replacement, text)
    return text


def _should_restore_e(base: str, endings: tuple[str, ...]) -> bool:
    if not base.endswith(endings):
        return False
    # Vowel-digraph stems like eat/seat/treat/break/speak/soak/avoid do not take silent 'e'
    if base.endswith(("eat", "oat", "eak", "oak", "oid")) and not base.endswith(
        ("creat", "permeat", "delineat", "nauseat", "ideat")
    ):
        return False
    return True


def lemmatize_token(token: str) -> str:
    """Lightweight rule-based lemmatizer safe for social media English text."""
    if token in IRREGULAR_LEMMAS:
        return IRREGULAR_LEMMAS[token]
    if len(token) <= 3 or token in PROTECTED_WORDS:
        return token

    # Plurals ending in -ies -> -y (e.g., stories -> story)
    if len(token) > 4 and token.endswith("ies"):
        return token[:-3] + "y"

    # Present participle -ing (e.g., waiting -> wait, booking -> book)
    if len(token) > 5 and token.endswith("ing"):
        base = token[:-3]
        if len(base) >= 3 and base[-1] == base[-2] and base[-1] not in "aeiouflsz":
            return base[:-1]
        if _should_restore_e(base, ("at", "iz", "iv", "ak", "av", "ov", "ur", "id", "ic")):
            return base + "e"
        return base

    # Past tense -ed (e.g., booked -> book, upgraded -> upgrade)
    if len(token) > 4 and token.endswith("ed"):
        base = token[:-2]
        if len(base) >= 3 and base[-1] == base[-2] and base[-1] not in "aeiouflsz":
            return base[:-1]
        if base.endswith("i") and len(base) > 2:
            return base[:-1] + "y"
        if _should_restore_e(base, ("at", "iz", "iv", "ov", "ur", "ag", "ac", "ud")):
            return base + "e"
        return base

    # Simple plurals -es / -s (skip words ending in -ss, -us, -is)
    if len(token) > 4 and ((token.endswith("es") and token[-3] in "sxz") or token.endswith(("ches", "shes"))):
        return token[:-2]
    if len(token) > 3 and token.endswith("s") and not token.endswith(("ss", "us", "is", "as")):
        return token[:-1]

    return token


def _coerce_text(text: object) -> str:
    """Coerce optional/non-string input to str, treating None and NaN as empty."""
    if isinstance(text, str):
        return text
    if text is None:
        return ""
    try:
        if math.isnan(text):
            return ""
    except TypeError:
        pass
    return str(text)


def count_social_artifacts(text: str) -> Dict[str, int]:
    """Count URLs, mentions, hashtags, standalone numbers, and non-ASCII chars."""
    raw = _coerce_text(text)
    return {
        "urls": len(URL_RE.findall(raw)),
        "mentions": len(MENTION_RE.findall(raw)),
        "hashtags": len(HASHTAG_RE.findall(raw)),
        "digits": len(DIGIT_RE.findall(raw)),
        "non_ascii_chars": len(NON_ASCII_RE.findall(raw)),
    }


def tokenize_raw(text: str) -> List[str]:
    """Lowercase alphabetic tokens (with contraction expansion) for EDA."""
    text = _coerce_text(text)
    text = html.unescape(text)
    text = URL_RE.sub(" ", text)
    text = MENTION_RE.sub(" ", text)
    text = HASHTAG_RE.sub(r" \1 ", text)
    text = text.lower()
    text = _expand_contractions(text)
    tokens = [tok.replace("'", "") for tok in ALPHA_TOKEN_RE.findall(text)]
    return [tok for tok in tokens if tok]


def extract_stopwords(text: str) -> List[str]:
    """Return all standard English stopwords occurring in raw text."""
    return [tok for tok in tokenize_raw(text) if tok in STOPWORDS]


def clean_text(
    text: str,
    keep_negations: bool = True,
    lemmatize: bool = True,
) -> str:
    """Clean a single social media post for modeling and real-time inference.

    Single source of truth called explicitly before TF-IDF vectorization so
    the serialized scikit-learn pipeline stays free of custom callables.
    """
    text = _coerce_text(text)

    text = html.unescape(text)
    text = URL_RE.sub(" ", text)
    text = MENTION_RE.sub(" ", text)
    text = HASHTAG_RE.sub(r" \1 ", text)
    text = text.lower()
    text = _expand_contractions(text)

    # Keep alphabetic tokens only (punctuation, digits, emojis removed)
    raw_tokens = [tok.replace("'", "") for tok in ALPHA_TOKEN_RE.findall(text)]
    stopword_set = MODEL_STOPWORDS if keep_negations else STOPWORDS

    cleaned_tokens: List[str] = []
    for tok in raw_tokens:
        if not tok or tok in stopword_set:
            continue
        # Keep short negation words ("no") and meaningful 2-char words like "ok"
        if len(tok) == 1:
            continue
        lemma = lemmatize_token(tok) if lemmatize else tok
        if lemma in stopword_set:
            continue
        cleaned_tokens.append(lemma)

    return MULTI_SPACE_RE.sub(" ", " ".join(cleaned_tokens)).strip()


def preprocess_steps(text: str) -> Dict[str, object]:
    """Return step-by-step transformation trace for Module 2 and the live UI."""
    raw = _coerce_text(text)
    unescaped = html.unescape(raw)
    no_noise = MULTI_SPACE_RE.sub(
        " ",
        HASHTAG_RE.sub(r" \1 ", MENTION_RE.sub(" ", URL_RE.sub(" ", unescaped))),
    ).strip()
    lowercased = _expand_contractions(no_noise.lower())
    tokens = [tok.replace("'", "") for tok in ALPHA_TOKEN_RE.findall(lowercased)]
    tokens = [tok for tok in tokens if tok]
    no_stopwords = [tok for tok in tokens if tok not in MODEL_STOPWORDS and len(tok) > 1]
    lemmatized = [lemmatize_token(tok) for tok in no_stopwords]
    final_tokens = [tok for tok in lemmatized if tok not in MODEL_STOPWORDS]
    return {
        "raw": raw,
        "noise_removed_lowercased": lowercased,
        "tokens": tokens,
        "stopwords_removed": no_stopwords,
        "lemmatized": final_tokens,
        "cleaned_text": " ".join(final_tokens),
        "removed_stopwords": [tok for tok in tokens if tok in MODEL_STOPWORDS],
    }
