"""Quality checks with the real model and the app's own database."""
import pytest

from nmu_assistant.config import load_settings
from nmu_assistant.embedder import Embedder
from questions import (
    ARABIC_HOLDOUT,
    ARABIC_TUNE,
    HOLDOUT,
    OFF_TOPIC_ARABIC,
    OFF_TOPIC_HOLDOUT,
    OFF_TOPIC_TUNE,
    TUNE,
)
from nmu_assistant.store import Store, StoreError


@pytest.fixture(scope="module")
def best():
    settings = load_settings()
    store = Store(settings.database_url)
    try:
        store.check(settings.embedding_model)
    except StoreError as error:
        pytest.skip(str(error))
    embedder = Embedder(settings.embedding_model)
    return lambda question: store.search(embedder.encode_question(question), 1)[0]


@pytest.mark.parametrize("labelled, minimum", [
    (TUNE, 28), (HOLDOUT, 26), (ARABIC_TUNE, 14), (ARABIC_HOLDOUT, 17),
])
def test_reworded_questions_find_their_answer(best, labelled, minimum):
    correct = sum(best(q).question in expected for q, expected in labelled)
    assert correct >= minimum


def test_off_topic_questions_stay_below_the_threshold(best):
    threshold = load_settings().match_threshold
    off_topic = OFF_TOPIC_TUNE + OFF_TOPIC_HOLDOUT + OFF_TOPIC_ARABIC
    assert [q for q in off_topic if best(q).score >= threshold] == []


@pytest.mark.parametrize("question, answer_to", [
    ("where is nmu", "Where is the university located?"),
    ("Who is the president of NMU?", "Who is the president of the university?"),
])
def test_nmu_abbreviation_is_understood(best, question, answer_to):
    match = best(question)
    assert match.question == answer_to
    assert match.score >= load_settings().match_threshold
