"""Decides where each answer comes from: the dataset first, then Groq."""
from dataclasses import dataclass

from .llm import LLMError, reply_language
from .store import StoreError

DATASET = "NMU dataset"
GROQ = "Groq AI"
NOTICE = "Notice"

WELCOME = "Hello! I'm the NMU Assistant. Ask me about New Mansoura University."
ARABIC_WELCOME = "أهلًا! أنا مساعد جامعة المنصورة الجديدة. اسألني عن الجامعة."
GREETINGS = {"hi", "hello", "hey", "hi there", "good morning", "good evening"}
ARABIC_GREETINGS = {
    "مرحبا", "أهلا", "اهلا", "هاي", "السلام عليكم", "سلام عليكم", "صباح الخير", "مساء الخير",
}
SUGGESTION_MINIMUM = 0.5  # off-topic questions score below this; see evaluate.py


@dataclass(frozen=True)
class Reply:
    text: str
    source: str = ""
    matched: str = ""  # the dataset question that was answered
    suggestions: tuple = ()


class Assistant:
    def __init__(self, embedder, store, llm, threshold):
        self.embedder = embedder
        self.store = store
        self.llm = llm
        self.threshold = threshold
        self.ready = False

    def prepare(self):
        """Load the model and check the database. Raises StoreError if it is unusable."""
        self.embedder.load()
        self.store.check(self.embedder.model_name)
        self.ready = True

    def ask(self, question):
        question = question.strip()
        greeting = question.lower().strip(" !.,?؟،")
        if greeting in GREETINGS:
            return Reply(WELCOME)
        if greeting in ARABIC_GREETINGS:
            return Reply(ARABIC_WELCOME)
        arabic = reply_language(question) == "Arabic"

        try:
            if not self.ready:
                self.prepare()
            matches = self.store.search(
                self.embedder.encode_question(question), k=10 if arabic else 5
            )
        except StoreError as error:
            self.ready = False
            return Reply(f"I can't look that up right now. {error}", NOTICE)

        stored = None
        if matches and matches[0].score >= self.threshold:
            stored = Reply(matches[0].answer, DATASET, matches[0].question)
        # The stored answers are in English, so Groq words the reply to an Arabic question.
        if stored and not arabic:
            return stored

        try:
            return Reply(self.llm.answer(question, matches), GROQ)
        except LLMError as error:
            if stored:
                return stored
            close = tuple(m.question for m in matches if m.score >= SUGGESTION_MINIMUM)[:3]
            text = f"I couldn't find that in the NMU dataset. {error}"
            if close:
                text += "\n\nDid you mean one of these?"
            return Reply(text, NOTICE, suggestions=close)


def build_assistant(settings):
    from .embedder import Embedder
    from .llm import GroqClient
    from .store import Store

    return Assistant(
        Embedder(settings.embedding_model),
        Store(settings.database_url),
        GroqClient(settings.groq_api_key, settings.groq_model),
        settings.match_threshold,
    )
