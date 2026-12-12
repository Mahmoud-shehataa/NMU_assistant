"""Settings, read from environment variables and the .env file."""
import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATASET_PATH = PROJECT_DIR / "data" / "Final_dataset.csv"


@dataclass(frozen=True)
class Settings:
    database_url: str = field(repr=False)
    groq_api_key: str = field(repr=False)
    groq_model: str
    embedding_model: str
    match_threshold: float


def load_settings():
    load_dotenv(PROJECT_DIR / ".env")
    password = os.getenv("NMU_DB_PASSWORD") or "nmu_local"
    return Settings(
        database_url=os.getenv("NMU_DATABASE_URL")
        or f"postgresql://nmu:{password}@127.0.0.1:5433/nmu",
        groq_api_key=(os.getenv("GROQ_API_KEY") or "").strip(),
        groq_model=os.getenv("GROQ_MODEL") or "openai/gpt-oss-20b",
        embedding_model=os.getenv("NMU_EMBEDDING_MODEL") or "paraphrase-multilingual-MiniLM-L12-v2",
        # Similarity needed to answer straight from the dataset. See evaluate.py.
        match_threshold=float(os.getenv("NMU_MATCH_THRESHOLD") or 0.7),
    )
