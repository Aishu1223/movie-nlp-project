"""
data_loader.py
Robust loader for the Cornell Movie-Dialogs Corpus TSV files.

Known quirks handled here (verified against the actual data before writing this):
1. All files are UTF-8 encoded with \r\n line endings.
2. `movie_lines.tsv` has 5 logical fields, but the free-text utterance
   (last field) sometimes itself contains literal tab characters, which
   breaks a naive split. We split with maxsplit=4 from the LEFT so the
   remainder (including any embedded tabs) is kept whole as the text field.
3. `movie_characters_metadata.tsv` has 6 logical fields, but a small number
   of rows have embedded tab characters INSIDE the character name field
   (not the last field). We fix this by splitting from the RIGHT to lock
   down the last 4 fields (movieID, movie_title, gender, credit_pos), and
   treating everything between the first field (characterID) and those
   last 4 as the (possibly tab-containing) name.
4. `movie_titles_metadata.tsv` and `movie_conversations.tsv` have a
   consistent field count across all rows, so a plain split is safe.
5. Genre lists and line-ID lists are stored in a non-standard pseudo-Python
   list format with NO commas, e.g. ['comedy' 'romance'] instead of
   ['comedy', 'romance']. A plain `ast.literal_eval` will fail on these, so
   we extract the quoted tokens with a regex instead.
"""

import os
import re
import pandas as pd

QUOTED_TOKEN_RE = re.compile(r"'([^']*)'")


def _parse_bracket_list(raw: str):
    """Parse Cornell's non-standard "['a' 'b' 'c']" format into a Python list."""
    if raw is None:
        return []
    return QUOTED_TOKEN_RE.findall(raw)


def load_titles(data_dir: str) -> pd.DataFrame:
    path = os.path.join(data_dir, "movie_titles_metadata.tsv")
    rows = []
    with open(path, encoding="utf-8") as f:
        for line_num, line in enumerate(f, 1):
            line = line.rstrip("\r\n")
            if not line:
                continue
            parts = line.split("\t")
            if len(parts) != 6:
                raise ValueError(
                    f"movie_titles_metadata.tsv line {line_num}: expected 6 "
                    f"fields, got {len(parts)}"
                )
            movie_id, title, year, rating, votes, genres = parts
            rows.append(
                {
                    "movie_id": movie_id,
                    "title": title,
                    "year": year,
                    "imdb_rating": float(rating) if rating not in ("", "?") else None,
                    "imdb_votes": int(votes) if votes not in ("", "?") else None,
                    "genres": _parse_bracket_list(genres),
                }
            )
    return pd.DataFrame(rows)


def load_characters(data_dir: str) -> pd.DataFrame:
    path = os.path.join(data_dir, "movie_characters_metadata.tsv")
    rows = []
    with open(path, encoding="utf-8") as f:
        for line_num, line in enumerate(f, 1):
            line = line.rstrip("\r\n")
            if not line:
                continue
            parts = line.split("\t")
            if len(parts) < 6:
                raise ValueError(
                    f"movie_characters_metadata.tsv line {line_num}: expected "
                    f">=6 fields, got {len(parts)}"
                )
            character_id = parts[0]
            credit_pos = parts[-1]
            gender = parts[-2]
            movie_title = parts[-3]
            movie_id = parts[-4]
            # Everything between characterID and the last 4 fixed fields is
            # the character name, even if it contains stray tab characters.
            name = "\t".join(parts[1:-4]).strip()
            rows.append(
                {
                    "character_id": character_id,
                    "character_name": name,
                    "movie_id": movie_id,
                    "movie_title": movie_title,
                    "gender": gender.strip().lower() if gender not in ("?", "", None) else None,
                    "credit_position": (
                        int(credit_pos)
                        if credit_pos not in ("", "?") and credit_pos.lstrip("-").isdigit()
                        else None
                    ),
                }
            )
    return pd.DataFrame(rows)


def load_lines(data_dir: str) -> pd.DataFrame:
    path = os.path.join(data_dir, "movie_lines.tsv")
    rows = []
    with open(path, encoding="utf-8") as f:
        for line_num, line in enumerate(f, 1):
            raw = line.rstrip("\r\n")
            if not raw:
                continue
            parts = raw.split("\t", 4)  # keep any tabs inside the utterance text
            if len(parts) < 5:
                # A line with genuinely no utterance text (rare, but be safe)
                parts = parts + [""] * (5 - len(parts))
            line_id, character_id, movie_id, character_name, text = parts
            rows.append(
                {
                    "line_id": line_id,
                    "character_id": character_id,
                    "movie_id": movie_id,
                    "character_name": character_name,
                    "text": text,
                }
            )
    return pd.DataFrame(rows)


def load_conversations(data_dir: str) -> pd.DataFrame:
    path = os.path.join(data_dir, "movie_conversations.tsv")
    rows = []
    with open(path, encoding="utf-8") as f:
        for line_num, line in enumerate(f, 1):
            line = line.rstrip("\r\n")
            if not line:
                continue
            parts = line.split("\t")
            if len(parts) != 4:
                raise ValueError(
                    f"movie_conversations.tsv line {line_num}: expected 4 "
                    f"fields, got {len(parts)}"
                )
            char1, char2, movie_id, line_ids_raw = parts
            rows.append(
                {
                    "character1_id": char1,
                    "character2_id": char2,
                    "movie_id": movie_id,
                    "line_ids": _parse_bracket_list(line_ids_raw),
                }
            )
    return pd.DataFrame(rows)


def load_all(data_dir: str):
    """Load all four core tables and return them as a dict of DataFrames."""
    return {
        "titles": load_titles(data_dir),
        "characters": load_characters(data_dir),
        "lines": load_lines(data_dir),
        "conversations": load_conversations(data_dir),
    }


if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    data_dir = os.path.join(here, "..", "data")
    tables = load_all(data_dir)
    for name, df in tables.items():
        print(f"{name}: {df.shape}")
        print(df.head(2))
        print()
