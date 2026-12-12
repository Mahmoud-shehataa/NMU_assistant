import numpy as np
import pytest

from nmu_assistant.store import Store, StoreError

ROWS = [("where?", "Gamasa"), ("who?", "The president")]
VECTORS = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)


def test_search_returns_closest_first(database_url):
    store = Store(database_url)
    store.replace_all(ROWS, VECTORS, "m")
    matches = store.search(np.array([0.8, 0.6], dtype=np.float32), k=2)
    assert [m.answer for m in matches] == ["Gamasa", "The president"]
    assert matches[0].score == pytest.approx(0.8, abs=1e-5)


def test_reloading_replaces_instead_of_adding(database_url):
    store = Store(database_url)
    store.replace_all(ROWS, VECTORS, "m")
    store.replace_all(ROWS, VECTORS, "m")
    assert store.check("m") == 2


def test_failed_reload_keeps_old_data(database_url):
    store = Store(database_url)
    store.replace_all(ROWS, VECTORS, "m")
    with pytest.raises(Exception):
        store.replace_all([ROWS[0], ROWS[0]], VECTORS, "m")  # duplicate question
    assert store.check("m") == 2


def test_empty_database_says_what_to_run(database_url):
    with pytest.raises(StoreError, match="ingest.py"):
        Store(database_url).check("m")
    with pytest.raises(StoreError, match="ingest.py"):
        Store(database_url).search(VECTORS[0])


def test_other_model_is_rejected(database_url):
    store = Store(database_url)
    store.replace_all(ROWS, VECTORS, "old")
    with pytest.raises(StoreError, match="another model"):
        store.check("new")


def test_stopped_database_raises_store_error():
    with pytest.raises(StoreError, match="not running"):
        Store("postgresql://nmu:x@127.0.0.1:1/nmu").search(VECTORS[0])
