import pytest

from nmu_assistant.assistant import DATASET, GROQ, NOTICE, Assistant
from nmu_assistant.llm import GroqClient, LLMError, reply_language
from nmu_assistant.store import Match, StoreError


class FakeEmbedder:
    model_name = "m"

    def load(self):
        pass

    def encode_question(self, question):
        return [1.0]


class FakeStore:
    def __init__(self, score=0.9, error=None):
        self.score, self.error = score, error

    def check(self, model_name):
        if self.error:
            raise self.error
        return 1

    def search(self, vector, k=5):
        if self.error:
            raise self.error
        return [Match("Where is NMU?", "Gamasa", self.score)]


class FakeLLM:
    def __init__(self, error=None):
        self.calls, self.error = [], error

    def answer(self, question, matches):
        self.calls.append((question, matches))
        if self.error:
            raise self.error
        return "from groq"


def build(score=0.9, store_error=None, llm_error=None):
    llm = FakeLLM(llm_error)
    return Assistant(FakeEmbedder(), FakeStore(score, store_error), llm, 0.6), llm


def test_good_match_uses_dataset_without_calling_groq():
    assistant, llm = build(score=0.6)
    reply = assistant.ask("where is it")
    assert (reply.text, reply.source, reply.matched) == ("Gamasa", DATASET, "Where is NMU?")
    assert llm.calls == []


def test_weak_match_asks_groq_once_with_context():
    assistant, llm = build(score=0.59)
    reply = assistant.ask("  something else ")
    assert (reply.text, reply.source) == ("from groq", GROQ)
    assert len(llm.calls) == 1
    assert llm.calls[0][0] == "something else"
    assert llm.calls[0][1][0].answer == "Gamasa"


def test_groq_failure_gives_message_and_close_questions():
    assistant, _ = build(score=0.5, llm_error=LLMError("Groq rejected the API key."))
    reply = assistant.ask("something else")
    assert reply.source == NOTICE
    assert "Groq rejected the API key." in reply.text
    assert reply.suggestions == ("Where is NMU?",)


def test_off_topic_gets_no_suggestions():
    assistant, _ = build(score=0.2, llm_error=LLMError("No key."))
    assert assistant.ask("capital of France").suggestions == ()


def test_database_failure_is_reported_and_recovers():
    assistant, llm = build(store_error=StoreError("The database is not running."))
    reply = assistant.ask("where is it")
    assert reply.source == NOTICE and "The database is not running." in reply.text
    assert llm.calls == []
    assistant.store.error = None
    assert assistant.ask("where is it").source == DATASET


@pytest.mark.parametrize("text", ["hi", "Hello!", " HEY "])
def test_greeting_needs_no_database(text):
    assistant, llm = build(store_error=StoreError("down"))
    assert "NMU" in assistant.ask(text).text
    assert llm.calls == []


def test_missing_groq_key_is_explained():
    with pytest.raises(LLMError, match="GROQ_API_KEY"):
        GroqClient("", "any-model").answer("q", [])


@pytest.mark.parametrize("question, language", [
    ("is there a dorm", "English"),
    ("هل يوجد سكن للطلاب؟", "Arabic"),
])
def test_reply_language_follows_the_question(question, language):
    assert reply_language(question) == language


def test_arabic_question_gets_groq_reply_even_for_a_good_match():
    assistant, llm = build(score=0.9)
    reply = assistant.ask("أين تقع الجامعة؟")
    assert (reply.text, reply.source) == ("from groq", GROQ)
    assert llm.calls[0][1][0].answer == "Gamasa"


def test_arabic_question_falls_back_to_dataset_without_groq():
    assistant, _ = build(score=0.9, llm_error=LLMError("No key."))
    reply = assistant.ask("أين تقع الجامعة؟")
    assert (reply.text, reply.source) == ("Gamasa", DATASET)


@pytest.mark.parametrize("text", ["مرحبا", "السلام عليكم", "أهلا!"])
def test_arabic_greeting_gets_arabic_welcome(text):
    assistant, llm = build(store_error=StoreError("down"))
    assert reply_language(assistant.ask(text).text) == "Arabic"
    assert llm.calls == []
