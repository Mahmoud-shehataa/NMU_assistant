"""Embeds data/Final_dataset.csv and stores it in PostgreSQL.

Run once after starting the database, and again whenever the CSV changes:
    python ingest.py
"""
import sys

import pandas as pd

from nmu_assistant.config import DATASET_PATH, load_settings
from nmu_assistant.embedder import Embedder
from nmu_assistant.store import Store, StoreError


def read_dataset(path=DATASET_PATH):
    """Return (question, answer) pairs without blank rows or invisible characters."""
    data = pd.read_csv(path, encoding="utf-8").dropna(subset=["Questions", "Answers"])
    rows = []
    for question, answer in zip(data["Questions"], data["Answers"]):
        question = " ".join(str(question).replace("\u200b", "").split())
        lines = str(answer).replace("\u200b", "").splitlines()
        answer = "\n".join(line.strip() for line in lines if line.strip())
        if question and answer:
            rows.append((question, answer))
    return rows


def main():
    settings = load_settings()
    rows = read_dataset()
    print(f"Embedding {len(rows)} questions with {settings.embedding_model}...")
    vectors = Embedder(settings.embedding_model).encode([question for question, _ in rows])
    try:
        Store(settings.database_url).replace_all(rows, vectors, settings.embedding_model)
    except StoreError as error:
        sys.exit(f"{error} Start it with: docker compose up -d")
    print(f"Stored {len(rows)} questions, answers and embeddings in PostgreSQL.")


if __name__ == "__main__":
    main()
