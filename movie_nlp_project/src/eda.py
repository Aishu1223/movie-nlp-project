"""
eda.py
Exploratory data analysis over the Cornell Movie-Dialogs Corpus.
Produces summary stats (printed + saved as text) and figures (saved as PNG).
"""

import os
from collections import Counter

import matplotlib
matplotlib.use("Agg")  # headless rendering
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

sns.set_theme(style="whitegrid")


def run_eda(tables: dict, out_dir: str):
    os.makedirs(out_dir, exist_ok=True)
    fig_dir = os.path.join(out_dir, "figures")
    os.makedirs(fig_dir, exist_ok=True)

    titles = tables["titles"]
    characters = tables["characters"]
    lines = tables["lines"]
    conversations = tables["conversations"]

    report_lines = []

    def log(msg=""):
        print(msg)
        report_lines.append(msg)

    log("=" * 60)
    log("CORNELL MOVIE-DIALOGS CORPUS -- EDA SUMMARY")
    log("=" * 60)
    log(f"Movies: {len(titles):,}")
    log(f"Characters: {len(characters):,}")
    log(f"Utterances (lines): {len(lines):,}")
    log(f"Conversational exchanges: {len(conversations):,}")
    log()

    # --- Genre distribution ---
    all_genres = Counter(g for genre_list in titles["genres"] for g in genre_list)
    log("Top 15 genres by movie count:")
    for genre, count in all_genres.most_common(15):
        log(f"  {genre:12s} {count:4d}")
    log()

    genre_df = pd.DataFrame(all_genres.most_common(15), columns=["genre", "count"])
    plt.figure(figsize=(9, 5))
    sns.barplot(data=genre_df, x="count", y="genre", color="#4C72B0")
    plt.title("Top 15 Movie Genres by Number of Movies")
    plt.xlabel("Number of movies")
    plt.ylabel("")
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, "genre_distribution.png"), dpi=150)
    plt.close()

    # --- Release year distribution ---
    years = pd.to_numeric(titles["year"].str.extract(r"(\d{4})")[0], errors="coerce").dropna()
    plt.figure(figsize=(9, 5))
    sns.histplot(years, bins=30, color="#55A868")
    plt.title("Movie Release Year Distribution")
    plt.xlabel("Year")
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, "release_year_distribution.png"), dpi=150)
    plt.close()

    # --- IMDB rating distribution ---
    plt.figure(figsize=(9, 5))
    sns.histplot(titles["imdb_rating"].dropna(), bins=25, color="#C44E52")
    plt.title("IMDB Rating Distribution")
    plt.xlabel("IMDB rating")
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, "imdb_rating_distribution.png"), dpi=150)
    plt.close()

    # --- Gender balance among labeled characters ---
    gender_counts = characters["gender"].value_counts(dropna=True)
    log("Gender distribution (labeled characters only):")
    for g, c in gender_counts.items():
        log(f"  {g}: {c:,}")
    log(f"  Unlabeled: {characters['gender'].isnull().sum():,}")
    log()

    plt.figure(figsize=(5, 5))
    gender_counts.plot(kind="pie", autopct="%1.1f%%", colors=["#4C72B0", "#DD8452"])
    plt.ylabel("")
    plt.title("Character Gender (labeled subset)")
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, "gender_distribution.png"), dpi=150)
    plt.close()

    # --- Utterance length distribution ---
    word_counts = lines["text"].str.split().str.len().fillna(0)
    log(f"Utterance word count: mean={word_counts.mean():.2f}, "
        f"median={word_counts.median():.1f}, max={int(word_counts.max())}")
    log()

    plt.figure(figsize=(9, 5))
    sns.histplot(word_counts[word_counts <= 60], bins=40, color="#8172B2")
    plt.title("Utterance Length Distribution (words, capped at 60)")
    plt.xlabel("Words per utterance")
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, "utterance_length_distribution.png"), dpi=150)
    plt.close()

    # --- Most talkative characters ---
    top_chars = (
        lines.groupby(["character_name", "movie_id"])
        .size()
        .sort_values(ascending=False)
        .head(15)
        .reset_index(name="num_lines")
    )
    log("Top 15 most talkative characters:")
    for _, row in top_chars.iterrows():
        log(f"  {row['character_name']:15s} ({row['movie_id']}): {row['num_lines']:,} lines")
    log()

    # --- Conversation length distribution ---
    conv_lengths = conversations["line_ids"].apply(len)
    log(f"Conversation length (# utterances): mean={conv_lengths.mean():.2f}, "
        f"median={conv_lengths.median():.1f}, max={conv_lengths.max()}")

    plt.figure(figsize=(9, 5))
    sns.histplot(conv_lengths[conv_lengths <= 20], bins=19, color="#64B5CD")
    plt.title("Conversation Length Distribution (utterances, capped at 20)")
    plt.xlabel("Utterances per conversation")
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, "conversation_length_distribution.png"), dpi=150)
    plt.close()

    with open(os.path.join(out_dir, "eda_summary.txt"), "w") as f:
        f.write("\n".join(report_lines))

    return {
        "genre_counts": all_genres,
        "gender_counts": gender_counts.to_dict(),
        "word_count_stats": word_counts.describe().to_dict(),
    }


if __name__ == "__main__":
    from data_loader import load_all

    here = os.path.dirname(os.path.abspath(__file__))
    data_dir = os.path.join(here, "..", "data")
    out_dir = os.path.join(here, "..", "outputs")
    tables = load_all(data_dir)
    run_eda(tables, out_dir)
