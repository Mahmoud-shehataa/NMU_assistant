import sys
import uuid
from pathlib import Path

import psycopg
import pytest
from psycopg.conninfo import make_conninfo

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from nmu_assistant.config import load_settings  # noqa: E402


@pytest.fixture
def database_url():
    """A throwaway database, so the tests cannot touch the app's own data."""
    url = load_settings().database_url
    try:
        db = psycopg.connect(url, autocommit=True, connect_timeout=3)
    except psycopg.OperationalError:
        pytest.skip("PostgreSQL is not running: docker compose up -d")
    name = "test_" + uuid.uuid4().hex
    with db:
        db.execute(f"CREATE DATABASE {name}")
        try:
            yield make_conninfo(url, dbname=name)
        finally:
            db.execute(f"DROP DATABASE {name} WITH (FORCE)")
