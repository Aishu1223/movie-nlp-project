"""
genre_classifier.py
Multi-label genre classification from movie dialogue text.

Task: given all the dialogue lines from a movie (concatenated + cleaned),
predict which genre(s) apply (e.g. comedy, drama, action...).

Pipeline: TF-IDF (word 1-2 grams) -> OneVsRest Logistic Regression.
Only the 10 most frequent genres are modeled (long-tail genres have too
few movies to learn from and would just inflate/deflate macro metrics).
"""

import json
import os

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, f1_score, hamming_loss
from sklearn.model_selection import train_test_split
from sklearn.multiclass import OneVsRestClassifier
from sklearn.preprocessing import MultiLabelBinarizer

from preprocess import clean_text

TOP_N_GENRES = 10
RANDOM_STATE = 42


def build_movie_corpus(tables: dict) -> pd.DataFrame:
    """Aggregate all dialogue lines per movie into one document, joined
    with that movie's genre labels."""
    lines = tables["lines"]
    titles = tables["titles"]

    per_movie_text = (
        lines.groupby("movie_id")["text"]
        .apply(lambda texts: " ".join(t for t in texts if isinstance(t, str)))
        .reset_index(name="raw_text")
    )

    df = titles.merge(per_movie_text, on="movie_id", how="inner")
    df = df[df["raw_text"].str.strip().str.len() > 0].reset_index(drop=True)
    return df


def restrict_to_top_genres(df: pd.DataFrame, top_n: int = TOP_N_GENRES):
    from collections import Counter

    counts = Counter(g for glist in df["genres"] for g in glist)
    top_genres = [g for g, _ in counts.most_common(top_n)]
    df = df.copy()
    df["genres_filtered"] = df["genres"].apply(
        lambda glist: [g for g in glist if g in top_genres]
    )
    # Drop movies left with no genre label after filtering
    df = df[df["genres_filtered"].str.len() > 0].reset_index(drop=True)
    return df, top_genres


def train_and_evaluate(tables: dict, model_dir: str, report_dir: str):
    os.makedirs(model_dir, exist_ok=True)
    os.makedirs(report_dir, exist_ok=True)

    df = build_movie_corpus(tables)
    df, top_genres = restrict_to_top_genres(df, TOP_N_GENRES)

    print(f"Movies usable for genre classification: {len(df)}")
    print(f"Modeling top {len(top_genres)} genres: {top_genres}")

    print("Cleaning text (this can take a minute over ~600 documents)...")
    df["clean_text"] = df["raw_text"].apply(
        lambda t: clean_text(t, remove_stopwords=True, lemmatize=True)
    )

    mlb = MultiLabelBinarizer(classes=top_genres)
    Y = mlb.fit_transform(df["genres_filtered"])
    X_text = df["clean_text"].values

    X_train_text, X_test_text, y_train, y_test = train_test_split(
        X_text, Y, test_size=0.2, random_state=RANDOM_STATE
    )

    vectorizer = TfidfVectorizer(
        max_features=20000,
        ngram_range=(1, 2),
        min_df=2,
        sublinear_tf=True,
    )
    X_train = vectorizer.fit_transform(X_train_text)
    X_test = vectorizer.transform(X_test_text)

    clf = OneVsRestClassifier(
        LogisticRegression(max_iter=2000, class_weight="balanced", random_state=RANDOM_STATE)
    )
    clf.fit(X_train, y_train)

    y_pred = clf.predict(X_test)

    report = classification_report(
        y_test, y_pred, target_names=top_genres, zero_division=0
    )
    micro_f1 = f1_score(y_test, y_pred, average="micro", zero_division=0)
    macro_f1 = f1_score(y_test, y_pred, average="macro", zero_division=0)
    h_loss = hamming_loss(y_test, y_pred)

    summary = (
        f"GENRE CLASSIFICATION RESULTS\n"
        f"{'=' * 60}\n"
        f"Train movies: {X_train.shape[0]}, Test movies: {X_test.shape[0]}\n"
        f"Vocabulary size: {len(vectorizer.vocabulary_)}\n\n"
        f"Micro F1: {micro_f1:.3f}\n"
        f"Macro F1: {macro_f1:.3f}\n"
        f"Hamming loss: {h_loss:.3f}\n\n"
        f"Per-genre report:\n{report}\n"
    )
    print(summary)

    with open(os.path.join(report_dir, "genre_classifier_report.txt"), "w") as f:
        f.write(summary)

    joblib.dump(vectorizer, os.path.join(model_dir, "genre_tfidf_vectorizer.joblib"))
    joblib.dump(clf, os.path.join(model_dir, "genre_classifier.joblib"))
    joblib.dump(mlb, os.path.join(model_dir, "genre_label_binarizer.joblib"))

    with open(os.path.join(model_dir, "top_genres.json"), "w") as f:
        json.dump(top_genres, f)

    return {
        "micro_f1": micro_f1,
        "macro_f1": macro_f1,
        "hamming_loss": h_loss,
        "top_genres": top_genres,
    }


def predict_genres(raw_text: str, model_dir: str, threshold: float = 0.35):
    vectorizer = joblib.load(os.path.join(model_dir, "genre_tfidf_vectorizer.joblib"))
    clf = joblib.load(os.path.join(model_dir, "genre_classifier.joblib"))
    mlb = joblib.load(os.path.join(model_dir, "genre_label_binarizer.joblib"))

    cleaned = clean_text(raw_text)
    X = vectorizer.transform([cleaned])
    probs = clf.predict_proba(X)[0]
    labels = [
        (genre, float(p))
        for genre, p in zip(mlb.classes_, probs)
        if p >= threshold
    ]
    labels.sort(key=lambda x: -x[1])
    if not labels:
        # fall back to the single best-scoring genre
        best_idx = int(np.argmax(probs))
        labels = [(mlb.classes_[best_idx], float(probs[best_idx]))]
    return labels


if __name__ == "__main__":
    from data_loader import load_all

    here = os.path.dirname(os.path.abspath(__file__))
    data_dir = os.path.join(here, "..", "data")
    model_dir = os.path.join(here, "..", "outputs", "models")
    report_dir = os.path.join(here, "..", "outputs")

    tables = load_all(data_dir)
    train_and_evaluate(tables, model_dir, report_dir)
