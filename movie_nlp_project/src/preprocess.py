"""
preprocess.py
Text cleaning and preprocessing utilities for the movie-dialogue corpus.
"""

import re
import string

import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

_NLTK_RESOURCES = [
    ("corpora/stopwords", "stopwords"),
    ("corpora/wordnet", "wordnet"),
    ("corpora/omw-1.4", "omw-1.4"),
]


def ensure_nltk_data():
    for path, pkg in _NLTK_RESOURCES:
        try:
            nltk.data.find(path)
        except LookupError:
            nltk.download(pkg, quiet=True)


ensure_nltk_data()

_STOPWORDS = set(stopwords.words("english"))
_LEMMATIZER = WordNetLemmatizer()
_URL_RE = re.compile(r"https?://\S+|www\.\S+")
_NON_ALPHA_RE = re.compile(r"[^a-z\s']")
_MULTISPACE_RE = re.compile(r"\s+")


def clean_text(text: str, remove_stopwords: bool = True, lemmatize: bool = True) -> str:
    """Lowercase, strip URLs/punctuation/digits, tokenize, optionally remove
    stopwords and lemmatize. Returns a cleaned, whitespace-joined string."""
    if not isinstance(text, str) or not text.strip():
        return ""

    t = text.lower()
    t = _URL_RE.sub(" ", t)
    t = _NON_ALPHA_RE.sub(" ", t)
    t = _MULTISPACE_RE.sub(" ", t).strip()

    tokens = t.split()
    if remove_stopwords:
        tokens = [tok for tok in tokens if tok not in _STOPWORDS]
    if lemmatize:
        tokens = [_LEMMATIZER.lemmatize(tok) for tok in tokens]
    return " ".join(tokens)


def basic_stats(text: str) -> dict:
    """Cheap per-utterance stats used for EDA (computed on the RAW text,
    before cleaning, so punctuation/case are preserved)."""
    if not isinstance(text, str):
        text = ""
    words = text.split()
    return {
        "char_len": len(text),
        "word_count": len(words),
        "exclaim_count": text.count("!"),
        "question_count": text.count("?"),
    }
