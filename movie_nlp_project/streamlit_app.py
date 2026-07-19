"""
streamlit_app.py
Streamlit front-end for the Cornell Movie-Dialogs NLP project.

Run locally:
    streamlit run streamlit_app.py

Deploy on Streamlit Community Cloud:
    1. Push this whole project folder to a public (or private) GitHub repo.
    2. Go to https://share.streamlit.io -> "New app".
    3. Pick your repo/branch, set "Main file path" to streamlit_app.py.
    4. Deploy. First boot will train models if outputs/models/ isn't in
       the repo (see NOTE below on file size).
"""

import os
import sys

import streamlit as st

HERE = os.path.dirname(os.path.abspath(__file__))
SRC_DIR = os.path.join(HERE, "src")
DATA_DIR = os.path.join(HERE, "data")
MODEL_DIR = os.path.join(HERE, "outputs", "models")
FIG_DIR = os.path.join(HERE, "outputs", "figures")
sys.path.insert(0, SRC_DIR)

st.set_page_config(page_title="Cornell Movie-Dialogs NLP", page_icon="🎬", layout="wide")


# ---------- cached loaders ----------

@st.cache_resource(show_spinner="Loading corpus tables...")
def get_tables():
    from data_loader import load_all
    return load_all(DATA_DIR)


@st.cache_resource(show_spinner="Loading / training chatbot (first run only)...")
def get_chatbot():
    from chatbot import RetrievalChatbot
    path = os.path.join(MODEL_DIR, "retrieval_chatbot.joblib")
    if os.path.exists(path):
        return RetrievalChatbot.load(path)
    bot = RetrievalChatbot().fit(get_tables())
    os.makedirs(MODEL_DIR, exist_ok=True)
    bot.save(path)
    return bot


@st.cache_resource(show_spinner="Loading / training genre classifier (first run only)...")
def get_genre_model():
    from genre_classifier import train_and_evaluate
    needed = [
        "genre_tfidf_vectorizer.joblib",
        "genre_classifier.joblib",
        "genre_label_binarizer.joblib",
        "top_genres.json",
    ]
    if not all(os.path.exists(os.path.join(MODEL_DIR, f)) for f in needed):
        os.makedirs(MODEL_DIR, exist_ok=True)
        train_and_evaluate(get_tables(), MODEL_DIR, os.path.join(HERE, "outputs"))
    return True  # model files are loaded fresh inside predict_genres()


# ---------- pages ----------

def page_chatbot():
    st.header("🎬 Retrieval-Based Movie-Dialogue Chatbot")
    st.caption(
        "Finds the most similar line ever spoken in the corpus and replies "
        "with whatever line came right after it in the original film. "
        "It only ever says things that already exist in the corpus."
    )

    bot = get_chatbot()

    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    user_input = st.chat_input("Say something...")
    if user_input:
        results = bot.reply(user_input, top_k=1)
        reply_text, score, matched_prompt = results[0]
        st.session_state.chat_history.append(
            {"user": user_input, "bot": reply_text, "matched": matched_prompt, "score": score}
        )

    for turn in st.session_state.chat_history:
        with st.chat_message("user"):
            st.write(turn["user"])
        with st.chat_message("assistant"):
            st.write(turn["bot"])
            with st.expander("Why this reply? (matched line + similarity)"):
                st.write(f"Closest corpus line: *\"{turn['matched']}\"*")
                st.write(f"Cosine similarity: {turn['score']:.3f}")

    if st.button("Clear chat"):
        st.session_state.chat_history = []
        st.rerun()


def page_genre_predictor():
    st.header("🎭 Movie Genre Predictor")
    st.caption(
        "Trained on whole-movie aggregated dialogue, so it works best on "
        "longer passages (a scene or transcript excerpt), not single "
        "one-line sentences. Predicted probabilities on short text will "
        "look less confidently separated -- that's expected, not a bug."
    )

    get_genre_model()
    from genre_classifier import predict_genres

    default_text = (
        "Freeze! Nobody move! Drop the gun right now or I swear I will "
        "shoot. We don't have time for this, get down on the ground now!"
    )
    text = st.text_area("Paste some dialogue / a scene excerpt:", value=default_text, height=150)
    threshold = st.slider("Probability threshold", 0.1, 0.9, 0.35, 0.05)

    if st.button("Predict genres"):
        if not text.strip():
            st.warning("Please enter some text.")
        else:
            preds = predict_genres(text, MODEL_DIR, threshold=threshold)
            st.subheader("Predicted genres")
            for genre, prob in preds:
                st.write(f"**{genre}** — {prob:.1%}")
                st.progress(min(prob, 1.0))


def page_eda():
    st.header("📊 Corpus Exploratory Data Analysis")

    summary_path = os.path.join(HERE, "outputs", "eda_summary.txt")
    if os.path.exists(summary_path):
        with open(summary_path) as f:
            st.text(f.read())
    else:
        st.info("Run `python main.py` once first to generate EDA outputs, "
                 "or click below to generate them now.")
        if st.button("Generate EDA now"):
            from eda import run_eda
            run_eda(get_tables(), os.path.join(HERE, "outputs"))
            st.rerun()

    if os.path.isdir(FIG_DIR):
        figs = sorted(f for f in os.listdir(FIG_DIR) if f.endswith(".png"))
        cols = st.columns(2)
        for i, fig in enumerate(figs):
            with cols[i % 2]:
                st.image(os.path.join(FIG_DIR, fig), caption=fig.replace("_", " ").replace(".png", ""))


def page_about():
    st.header("ℹ️ About this project")
    st.markdown(
        """
        Built on the **Cornell Movie-Dialogs Corpus**: 617 movies, 9,035
        characters, 304,713 lines of dialogue, 83,097 conversational
        exchanges.

        **Pages in this app:**
        - **Chatbot** — retrieval-based (TF-IDF + cosine similarity), no
          generative model, so it never hallucinates but also never says
          anything original.
        - **Genre Predictor** — multi-label classifier (TF-IDF + One-vs-Rest
          Logistic Regression) over the 10 most common genres.
          Micro F1 ≈ 0.66, Macro F1 ≈ 0.60 on held-out movies.
        - **EDA** — genre/year/rating/gender/length distributions.

        See the project `README.md` for full details and known
        limitations.
        """
    )


# ---------- router ----------

PAGES = {
    "Chatbot": page_chatbot,
    "Genre Predictor": page_genre_predictor,
    "EDA Dashboard": page_eda,
    "About": page_about,
}

st.sidebar.title("🎬 Movie-Dialogs NLP")
choice = st.sidebar.radio("Go to", list(PAGES.keys()))
PAGES[choice]()
