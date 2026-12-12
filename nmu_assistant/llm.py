"""Groq fallback for questions the dataset does not answer."""
import re

CONTACT_ENTRY = "Q: What is the university's email address?\nA: info@nmu.edu.eg"

# Without this the model misspells staff names when it writes them in Arabic.
NAMES_NOTE = (
    " Write every person's name in English letters, exactly as in the entries,"
    " for example: العميد هو Dr. Ahmed Ali."
)

SYSTEM_PROMPT = """You are NMU Assistant, a helper for students of New Mansoura University (NMU) in Egypt.
You receive a question and some entries from the university's question-and-answer dataset. First decide which kind of question it is.

1. University question: anything about studying, grades, exams, courses, staff, fees, admission, rules or facilities, even if NMU is not named. "How long is the exam?" means the exam at NMU. If unsure, choose this kind.
- Use only facts written in the entries. Never add steps, percentages or advice of your own, even as an example.
- If the entries do not contain the answer, say you don't have that information and suggest emailing info@nmu.edu.eg.

2. General knowledge question, such as geography, science or sport.
- Ignore the entries and answer it yourself, briefly. Do not mention the university.

Reply in the language you are told to use, in plain text without Markdown, in at most a few sentences."""


def reply_language(question):
    """Stated in every request: left to choose, the model answers English in Arabic."""
    return "Arabic" if re.search(r"[\u0600-\u06FF]", question) else "English"


class LLMError(Exception):
    """Groq could not answer. The message is safe to show to the user."""


class GroqClient:
    def __init__(self, api_key, model):
        self.api_key = api_key
        self.model = model
        self._client = None

    def answer(self, question, matches):
        if not self.api_key:
            raise LLMError("The AI fallback is off: add GROQ_API_KEY to the .env file.")

        import groq

        if self._client is None:
            self._client = groq.Groq(api_key=self.api_key, timeout=20, max_retries=1)
        entries = "\n\n".join([CONTACT_ENTRY] + [f"Q: {m.question}\nA: {m.answer}" for m in matches])
        language = reply_language(question)
        options = {}
        if self.model.startswith("openai/gpt-oss"):
            options["reasoning_effort"] = "low"
        try:
            response = self._client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": (
                        f"Dataset entries:\n{entries}\n\nQuestion: {question}\n\n"
                        f"Reply in {language}."
                        + (NAMES_NOTE if language == "Arabic" else "")
                    )},
                ],
                temperature=0.2,
                max_completion_tokens=1024,
                **options,
            )
        except (groq.AuthenticationError, groq.PermissionDeniedError) as error:
            raise LLMError("Groq rejected the API key. Check GROQ_API_KEY in the .env file.") from error
        except groq.NotFoundError as error:
            raise LLMError(f"Groq no longer offers {self.model}. Set GROQ_MODEL in the .env file.") from error
        except groq.RateLimitError as error:
            raise LLMError("The Groq usage limit was reached. Try again in a minute.") from error
        except groq.APIConnectionError as error:  # includes timeouts
            raise LLMError("Groq could not be reached. Check the internet connection.") from error
        except groq.APIError as error:
            raise LLMError("Groq returned an error. Try again later.") from error

        text = (response.choices[0].message.content or "").strip()
        text = re.sub(r"\*\*(.+?)\*\*", r"\1", text)  # the window shows plain text
        if not text:
            raise LLMError("Groq returned an empty answer. Try rewording the question.")
        return text
