# Cornell Movie-Dialogs NLP Project

An end-to-end NLP pipeline built on the [Cornell Movie-Dialogs Corpus](https://www.cs.cornell.edu/~cristian/Cornell_Movie-Dialogs_Corpus.html):
617 movies, 9,035 characters, 304,713 lines of dialogue, and 83,097
conversational exchanges.

## What this project does

1. **Robust data loading** (`src/data_loader.py`) — parses all four core
   TSV files, correctly handling real quirks found in the raw data:
   embedded tab characters inside a small number of free-text fields, and
   a non-standard `['a' 'b']` list format (no commas) for genres and
   line-ID lists.
2. **EDA** (`src/eda.py`) — genre, release-year, rating, gender, and
   utterance/conversation-length distributions, saved as PNG figures plus
   a text summary.
3. **Text preprocessing** (`src/preprocess.py`) — lowercasing, URL
   stripping, punctuation/digit removal, stopword removal, lemmatization.
4. **Genre classifier** (`src/genre_classifier.py`) — a multi-label
   classifier (TF-IDF + One-vs-Rest Logistic Regression) that predicts a
   movie's genre(s) from its aggregated dialogue text.
5. **Retrieval-based chatbot** (`src/chatbot.py`) — given a user message,
   finds the most similar line ever spoken in the corpus (TF-IDF + cosine
   similarity) and replies with whatever line followed it in that
   original conversation.
6. **`main.py`** — orchestrates the full pipeline end to end.

## Setup

```bash
pip install -r requirements.txt
```

(First run will also auto-download small NLTK resources: stopwords,
wordnet, omw-1.4.)

## Usage

```bash
# Full pipeline: load data -> EDA -> train genre classifier -> train chatbot
python3 main.py

# Skip EDA plotting (faster re-runs)
python3 main.py --skip-eda

# Drop into an interactive chat session at the end
python3 main.py --chat

# Skip everything and just chat with a previously-trained bot
python3 main.py --skip-eda --skip-classifier --skip-chatbot --chat
```

## Outputs

- `outputs/eda_summary.txt` — plain-text EDA summary
- `outputs/figures/*.png` — 6 EDA charts
- `outputs/genre_classifier_report.txt` — precision/recall/F1 per genre
- `outputs/models/` — saved TF-IDF vectorizers, classifier, label
  binarizer, and the chatbot's retrieval index (all via `joblib`)

## Results snapshot (top-10 genres, 608 usable movies)

| Metric | Score |
|---|---|
| Micro F1 | 0.66 |
| Macro F1 | 0.60 |
| Hamming loss | 0.17 |

`drama`, `thriller`, and `crime` are learned best (more training examples,
more distinctive vocabulary); `adventure` and `mystery` are weakest (fewer
examples, more vocabulary overlap with other genres).

## Streamlit web app

`streamlit_app.py` wraps the chatbot, genre predictor, and EDA charts in a
browser UI with sidebar navigation (Chatbot / Genre Predictor / EDA
Dashboard / About).

### Run locally

```bash
pip install -r requirements.txt   # now includes streamlit
streamlit run streamlit_app.py
```

This opens `http://localhost:8501` in your browser. The chatbot and
genre classifier load the pre-trained models already included in
`outputs/models/` — if those files are missing for any reason, the app
will train them automatically on first load (takes ~1 minute).

### Deploy on Streamlit Community Cloud (free, easiest option)

1. Push this whole project folder to a **public GitHub repo** (Streamlit
   Cloud free tier requires the repo to be public, or you need a paid
   plan for private repos).
   ```bash
   git init
   git add .
   git commit -m "Cornell movie dialogs NLP project"
   git remote add origin https://github.com/<your-username>/<repo-name>.git
   git push -u origin main
   ```
2. Go to **https://share.streamlit.io**, sign in with GitHub.
3. Click **"New app"**, select your repo/branch, and set:
   - **Main file path**: `streamlit_app.py`
4. Click **Deploy**. Streamlit Cloud will `pip install -r requirements.txt`
   automatically and launch the app — you'll get a public URL like
   `https://<something>.streamlit.app`.

**One thing to watch:** `outputs/models/retrieval_chatbot.joblib` is
~38 MB and `data/movie_lines.tsv` is ~25 MB. GitHub's per-file limit is
100 MB, so both are fine to commit directly — no Git LFS needed. If your
total repo size becomes an issue, you can instead `.gitignore` the
`outputs/models/` folder and let the app train fresh on first boot (it
already has fallback logic to do this in `get_chatbot()` and
`get_genre_model()` in `streamlit_app.py`), at the cost of a slower first
load (~1 minute) after every redeploy.

### Deploy elsewhere (Render, Railway, Hugging Face Spaces, etc.)

Any host that can run `streamlit run streamlit_app.py --server.port $PORT
--server.address 0.0.0.0` and has your `requirements.txt` installed will
work the same way. The app has no external API dependencies, so there's
nothing else to configure.

## Known limitations (documented honestly, not glossed over)

- The genre classifier is trained on **whole-movie aggregated dialogue**
  (hundreds of lines per document). Feeding it a single short sentence at
  inference time is out-of-distribution — predicted probabilities cluster
  around 0.4–0.5 rather than confidently separating one genre from
  another. It is best used on full transcripts, not one-off sentences.
- Only ~3,015 of 9,035 characters (33%) have a labeled gender and ~2,679
  have a labeled credit position, per the original corpus's collection
  process — this is a limitation of the source data, not of this code.
- The chatbot is retrieval-based, not generative: it can only reply with
  lines that already exist in the corpus. It will never say anything
  original, but it also never hallucinates or produces unstable output.
- Genre modeling is restricted to the 10 most frequent genres; rare
  genres (`animation`, `western`, etc.) have too few movies (<20) to
  train a reliable classifier and were excluded rather than reported
  with misleadingly noisy metrics.
