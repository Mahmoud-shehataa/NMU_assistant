"""Measures how well the search finds the right answer. Needs a filled database.

    python evaluate.py
"""
import sys

from nmu_assistant.config import PROJECT_DIR, load_settings
from nmu_assistant.embedder import Embedder
from nmu_assistant.store import Store

sys.path.insert(0, str(PROJECT_DIR / "tests"))
import questions as labelled  # noqa: E402


def main():
    sys.stdout.reconfigure(encoding="utf-8")  # Arabic in the Windows console
    settings = load_settings()
    embedder = Embedder(settings.embedding_model)
    store = Store(settings.database_url)
    store.check(settings.embedding_model)
    threshold = settings.match_threshold

    def best(question):
        return store.search(embedder.encode_question(question), 1)[0]

    print(f"Model {settings.embedding_model}, threshold {threshold}\n")
    for name in ("TUNE", "HOLDOUT", "ARABIC_TUNE", "ARABIC_HOLDOUT"):
        found = [(q, expected, best(q)) for q, expected in getattr(labelled, name)]
        right = [m.question in expected for _, expected, m in found]
        direct = [ok for ok, (_, _, m) in zip(right, found) if m.score >= threshold]
        print(f"{name}: {sum(right)}/{len(found)} closest question is correct; "
              f"{len(direct)} reach the threshold, {sum(direct)} of them correctly")
        for ok, (question, _, match) in zip(right, found):
            if not ok:
                print(f"   wrong {match.score:.2f}  {question}  ->  {match.question}")
    for name in ("OFF_TOPIC_TUNE", "OFF_TOPIC_HOLDOUT", "OFF_TOPIC_ARABIC", "UNANSWERABLE"):
        found = [(q, best(q)) for q in getattr(labelled, name)]
        wrong = [(q, m) for q, m in found if m.score >= threshold]
        print(f"{name}: {len(wrong)}/{len(found)} wrongly reach the threshold")
        for question, match in wrong:
            print(f"   {match.score:.2f}  {question}  ->  {match.question}")


if __name__ == "__main__":
    main()
