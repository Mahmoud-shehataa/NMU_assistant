# NMU Assistant

A desktop chatbot that answers questions about New Mansoura University.

<p align="center">
  <img src="data/images/nmu-assistant.png"
       alt="The NMU Assistant window answering a question in Arabic"
       width="450">
</p>

1. Your question is turned into a vector with `paraphrase-multilingual-MiniLM-L12-v2`, which understands
   English and Arabic.
2. PostgreSQL (pgvector) finds the closest question in the dataset.
3. If the match is good (similarity of 0.7 or more), the dataset answer is shown.
4. Otherwise the question and the five closest entries go to Groq, which writes the answer.
5. For Arabic questions, Groq writes the reply in Arabic from the ten closest entries. If Groq is
   unavailable, a good match shows the English dataset answer.

## Set up once

You need Python 3.9 and Docker Desktop.

    python -m venv venv
    venv\Scripts\activate
    pip install -r requirements.txt
    docker compose up -d
    python ingest.py

For the Groq fallback, create a key at https://console.groq.com/keys and add this line to `.env`:

    GROQ_API_KEY=your_key

## Run

Start Docker Desktop, then:

    docker compose up -d
    python main.py

Run `python ingest.py` again whenever `data/Final_dataset.csv` changes.

## Check quality

    python evaluate.py      (search accuracy on 100 reworded questions)
    python -m pytest tests  (automated tests)

## Folders

| Path | Contents |
|---|---|
| `main.py` | Starts the app |
| `ingest.py` | Loads the dataset into the database |
| `evaluate.py` | Measures search accuracy |
| `nmu_assistant/` | The app: `window.py` (window), `assistant.py` (chooses dataset or Groq), `store.py` (PostgreSQL), `embedder.py` (text to vectors), `llm.py` (Groq), `config.py` (settings) |
| `data/Final_dataset.csv` | The questions and answers. Edit this one |
| `tests/` | Automated tests and labelled questions |
| `docs/` | Design and plan |
| `archive/` | Scripts, datasets and backup from the 2023 version. The app does not use them |

Arabic questions and questions without a good match are sent to Groq, so do not type private information.
