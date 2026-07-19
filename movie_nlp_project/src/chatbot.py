"""
chatbot.py
A retrieval-based chatbot: given a user utterance, finds the most similar
utterance previously spoken in the corpus (via TF-IDF cosine similarity)
and replies with the line that came right after it in the same conversation.

This is intentionally simple (no deep learning / seq2seq) so it is fast to
build, has no training instability, and is fully explainable -- a sensible
baseline before investing in a generative model.
"""

import os

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from preprocess import clean_text


class RetrievalChatbot:
    def __init__(self):
        self.vectorizer = None
        self.matrix = None
        self.prompt_line_ids = None   # line_id of each indexed "prompt" utterance
        self.reply_lookup = None      # line_id -> reply text
        self.prompt_texts_raw = None  # for showing the matched line back to the user

    def fit(self, tables: dict):
        lines = tables["lines"]
        conversations = tables["conversations"]

        line_text = dict(zip(lines["line_id"], lines["text"]))

        prompts_raw, prompt_ids, replies = [], [], []
        for line_ids in conversations["line_ids"]:
            for i in range(len(line_ids) - 1):
                cur_id, nxt_id = line_ids[i], line_ids[i + 1]
                cur_text = line_text.get(cur_id)
                nxt_text = line_text.get(nxt_id)
                if not cur_text or not nxt_text:
                    continue
                prompts_raw.append(cur_text)
                prompt_ids.append(cur_id)
                replies.append(nxt_text)

        self.prompt_texts_raw = prompts_raw
        self.prompt_line_ids = prompt_ids
        self.reply_lookup = dict(zip(prompt_ids, replies))

        cleaned_prompts = [clean_text(t) for t in prompts_raw]
        self.vectorizer = TfidfVectorizer(max_features=50000, ngram_range=(1, 2), min_df=2)
        self.matrix = self.vectorizer.fit_transform(cleaned_prompts)
        return self

    def reply(self, user_text: str, top_k: int = 1):
        cleaned = clean_text(user_text)
        if not cleaned:
            return [("...", 0.0, "(empty input after cleaning)")]
        query_vec = self.vectorizer.transform([cleaned])
        sims = cosine_similarity(query_vec, self.matrix)[0]
        top_idx = sims.argsort()[::-1][:top_k]

        results = []
        for idx in top_idx:
            line_id = self.prompt_line_ids[idx]
            matched_prompt = self.prompt_texts_raw[idx]
            reply_text = self.reply_lookup[line_id]
            results.append((reply_text, float(sims[idx]), matched_prompt))
        return results

    def save(self, path: str):
        joblib.dump(
            {
                "vectorizer": self.vectorizer,
                "matrix": self.matrix,
                "prompt_line_ids": self.prompt_line_ids,
                "reply_lookup": self.reply_lookup,
                "prompt_texts_raw": self.prompt_texts_raw,
            },
            path,
        )

    @classmethod
    def load(cls, path: str):
        data = joblib.load(path)
        bot = cls()
        bot.vectorizer = data["vectorizer"]
        bot.matrix = data["matrix"]
        bot.prompt_line_ids = data["prompt_line_ids"]
        bot.reply_lookup = data["reply_lookup"]
        bot.prompt_texts_raw = data["prompt_texts_raw"]
        return bot


if __name__ == "__main__":
    from data_loader import load_all

    here = os.path.dirname(os.path.abspath(__file__))
    data_dir = os.path.join(here, "..", "data")
    model_dir = os.path.join(here, "..", "outputs", "models")
    os.makedirs(model_dir, exist_ok=True)

    tables = load_all(data_dir)
    bot = RetrievalChatbot().fit(tables)
    bot.save(os.path.join(model_dir, "retrieval_chatbot.joblib"))

    for test_input in [
        "How are you doing today?",
        "I love you.",
        "What happened to the money?",
        "Where were you last night?",
    ]:
        best_reply, score, matched = bot.reply(test_input)[0]
        print(f"User: {test_input}")
        print(f"  (matched closest to: {matched!r}, sim={score:.3f})")
        print(f"Bot: {best_reply}")
        print()
