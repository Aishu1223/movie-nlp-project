#!/usr/bin/env python3
"""
main.py
End-to-end pipeline entry point for the Cornell Movie-Dialogs NLP project.

Usage:
    python3 main.py                  # run full pipeline (load -> EDA -> train -> demo)
    python3 main.py --skip-eda       # skip EDA plotting (faster)
    python3 main.py --chat           # interactive chatbot session after training
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))

from data_loader import load_all
from eda import run_eda
from genre_classifier import train_and_evaluate, predict_genres
from chatbot import RetrievalChatbot

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "data")
OUT_DIR = os.path.join(HERE, "outputs")
MODEL_DIR = os.path.join(OUT_DIR, "models")


def main():
    parser = argparse.ArgumentParser(description="Cornell Movie-Dialogs NLP pipeline")
    parser.add_argument("--skip-eda", action="store_true", help="skip EDA plot generation")
    parser.add_argument("--skip-classifier", action="store_true", help="skip genre classifier training")
    parser.add_argument("--skip-chatbot", action="store_true", help="skip chatbot training")
    parser.add_argument("--chat", action="store_true", help="open an interactive chat session at the end")
    args = parser.parse_args()

    os.makedirs(MODEL_DIR, exist_ok=True)

    print("STEP 1/4: Loading data...")
    tables = load_all(DATA_DIR)
    print(f"  Loaded {len(tables['titles'])} movies, {len(tables['characters'])} characters, "
          f"{len(tables['lines'])} lines, {len(tables['conversations'])} conversations.\n")

    if not args.skip_eda:
        print("STEP 2/4: Running EDA...")
        run_eda(tables, OUT_DIR)
        print(f"  Figures saved to {os.path.join(OUT_DIR, 'figures')}\n")
    else:
        print("STEP 2/4: Skipped EDA.\n")

    if not args.skip_classifier:
        print("STEP 3/4: Training genre classifier...")
        metrics = train_and_evaluate(tables, MODEL_DIR, OUT_DIR)
        print(f"  Micro F1: {metrics['micro_f1']:.3f} | Macro F1: {metrics['macro_f1']:.3f}\n")
    else:
        print("STEP 3/4: Skipped genre classifier training.\n")

    if not args.skip_chatbot:
        print("STEP 4/4: Training retrieval chatbot...")
        bot = RetrievalChatbot().fit(tables)
        bot.save(os.path.join(MODEL_DIR, "retrieval_chatbot.joblib"))
        print("  Chatbot index built and saved.\n")
    else:
        print("STEP 4/4: Skipped chatbot training.\n")
        bot = None

    print("Pipeline complete. See outputs/ for figures, reports, and saved models.")

    if args.chat:
        if bot is None:
            bot = RetrievalChatbot.load(os.path.join(MODEL_DIR, "retrieval_chatbot.joblib"))
        print("\n--- Interactive chat (type 'quit' to exit) ---")
        while True:
            try:
                user_in = input("You: ").strip()
            except EOFError:
                break
            if user_in.lower() in ("quit", "exit"):
                break
            reply, score, matched = bot.reply(user_in)[0]
            print(f"Bot: {reply}")


if __name__ == "__main__":
    main()
