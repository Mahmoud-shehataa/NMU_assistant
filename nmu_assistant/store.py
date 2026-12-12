"""Questions, answers and embeddings in PostgreSQL with pgvector."""
from dataclasses import dataclass

import psycopg
from pgvector.psycopg import register_vector


class StoreError(Exception):
    """The database cannot be reached or has not been filled."""


@dataclass(frozen=True)
class Match:
    question: str
    answer: str
    score: float  # cosine similarity to the user's question; 1.0 is identical


class Store:
    def __init__(self, url):
        self.url = url

    def _connect(self):
        # One short connection per call, so the app recovers if the database restarts.
        try:
            return psycopg.connect(self.url, connect_timeout=5)
        except psycopg.OperationalError as error:
            raise StoreError("The database is not running.") from error

    def replace_all(self, rows, vectors, model_name):
        """Replace the whole dataset in one transaction. A failure keeps the old data."""
        if not rows or len(rows) != len(vectors):
            raise ValueError("Every row needs exactly one embedding.")
        size = len(vectors[0])
        with self._connect() as db:
            db.execute("CREATE EXTENSION IF NOT EXISTS vector")
            register_vector(db)
            db.execute("DROP TABLE IF EXISTS qa")
            db.execute("DROP TABLE IF EXISTS qa_info")
            db.execute(
                "CREATE TABLE qa ("
                "id integer GENERATED ALWAYS AS IDENTITY PRIMARY KEY, "
                "question text NOT NULL UNIQUE, "
                "answer text NOT NULL, "
                f"embedding vector({int(size)}) NOT NULL)"
            )
            db.execute("CREATE TABLE qa_info (model text NOT NULL)")
            db.execute("INSERT INTO qa_info VALUES (%s)", (model_name,))
            with db.cursor() as cursor:
                cursor.executemany(
                    "INSERT INTO qa (question, answer, embedding) VALUES (%s, %s, %s)",
                    [(q, a, v) for (q, a), v in zip(rows, vectors)],
                )

    def check(self, model_name):
        """Return the number of rows, or raise StoreError if the app cannot use them."""
        with self._connect() as db:
            try:
                count = db.execute("SELECT count(*) FROM qa").fetchone()[0]
                stored = db.execute("SELECT model FROM qa_info").fetchone()
            except psycopg.errors.UndefinedTable as error:
                raise StoreError("The database is empty. Run: python ingest.py") from error
        if not count or not stored:
            raise StoreError("The database is empty. Run: python ingest.py")
        if stored[0] != model_name:
            raise StoreError("The database was filled with another model. Run: python ingest.py")
        return count

    def search(self, vector, k=5):
        """Return the k stored questions closest to the vector, best first."""
        try:
            with self._connect() as db:
                register_vector(db)
                rows = db.execute(
                    "SELECT question, answer, 1 - (embedding <=> %s) FROM qa "
                    "ORDER BY embedding <=> %s LIMIT %s",
                    (vector, vector, k),
                ).fetchall()
        except psycopg.ProgrammingError as error:  # no table or no vector extension
            raise StoreError("The database is empty. Run: python ingest.py") from error
        except psycopg.Error as error:
            raise StoreError("The database search failed.") from error
        return [Match(q, a, float(score)) for q, a, score in rows]
