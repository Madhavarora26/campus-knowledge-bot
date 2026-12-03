# Campus Knowledge Bot

A beginner-friendly RAG chatbot: Python, Streamlit, scikit-learn (TF-IDF + cosine similarity)
and an optional NVIDIA-hosted LLM via the OpenAI-compatible SDK.

> `library.md`, `labs.md` and `clubs.md` contain FICTIONAL campus information for learning.

## How it works
1. Load `.md`/`.txt` files from `knowledge/`, clean them and split into chunks.
2. Build a TF-IDF index over the chunks.
3. For each question, retrieve the top-k chunks by cosine similarity.
4. Send the chunks and the question to the NVIDIA model, which answers only from them and cites files.

Without a key the app shows a "Retrieval-only demo".

## Run locally (Windows PowerShell)
    py -m venv .venv
    .\.venv\Scripts\python -m pip install -r requirements.txt
    .\.venv\Scripts\python -m pytest
    .\.venv\Scripts\python -m streamlit run app.py

Copy `.env.example` to `.env` and add `NVIDIA_API_KEY` and `NVIDIA_MODEL`. Never commit `.env`.

## Deploy (Streamlit Community Cloud)
1. Push this repo to GitHub (never commit `.env`).
2. On share.streamlit.io choose the repo, branch `main`, main file `app.py`.
3. In Advanced settings -> Secrets add:

       NVIDIA_API_KEY = "your key"
       NVIDIA_MODEL = "your model id"

## Attribution
`knowledge/google.txt`, `microsoft.txt`, `nvidia.txt`, `spacex.txt` and `tesla.txt` are text from
Wikipedia, licensed under CC BY-SA 4.0 (https://creativecommons.org/licenses/by-sa/4.0/).
They may be out of date.
