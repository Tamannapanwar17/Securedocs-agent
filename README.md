# SecureDocs Agent: Agentic RAG Chatbot

Ask questions about your PDFs by typing or speaking. The agent retrieves passages, grades them, retries with a rewritten query when nothing relevant is found, and streams an answer with page citations. Models run locally with Ollama and Whisper.

## Demo

[▶ Watch the demo]([demo/securedocs_demo.mp4](https://github.com/Tamannapanwar17/Securedocs-agent/blob/main/securedocs_demo.mp4)) (waiting time trimmed)

## How it works

```mermaid
flowchart TD
    Q[Question: text or voice] --> P[Prepare: standalone query]
    P --> R[Retrieve top 5 chunks]
    R --> G[Grade each chunk]
    G -->|relevant found| A[Generate cited answer]
    G -->|nothing relevant| W[Rewrite query, max 2 retries]
    W --> R
    G -->|retries used up| A
    A --> S[Stream to UI and save chat]
```

## Features

- PDF upload with page citations
- Self-correcting retrieval using a LangGraph workflow
- Streaming answers over Server-Sent Events
- Persistent chats in SQLite, with automatic topic titles and latest chat first
- Voice questions with faster-whisper

## Quickstart

Requirements: Python 3.10+ (3.12 used) and [Ollama](https://ollama.com).

```powershell
git clone https://github.com/Tamannapanwar17/securedocs-agent.git
cd securedocs-agent
ollama pull llama3.2
ollama pull nomic-embed-text
python -m venv .venv
.venv\Scripts\activate          # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.api:app             # terminal 1
python -m streamlit run ui.py   # terminal 2 (activate .venv first)
```

Open http://localhost:8501. The Whisper model downloads on first voice use.

## Components

| Part | Technology | File |
|---|---|---|
| Agent workflow | LangGraph, LangChain | `app/graph.py` |
| Ingestion and vector store | PyPDF, InMemoryVectorStore | `app/ingest.py` |
| API and chat list | FastAPI | `app/api.py` |
| UI and voice input | Streamlit, faster-whisper | `ui.py` |
| LLM and embeddings | llama3.2, nomic-embed-text | Ollama |

## API

| Endpoint | Purpose |
|---|---|
| `POST /upload` | Index a PDF |
| `POST /chat` | Ask a question (streamed) |
| `GET /conversations` | List saved chats |
| `GET /history/{thread_id}` | Load one chat |

## Data storage

Everything stays in `data/` (not committed): uploaded PDFs, `store.json` (vectors), `chats.db` (messages) and `app.db` (chat titles).

## Troubleshooting

- **"Couldn't find that in the documents":** wait for the `Indexed ... chunks` message after uploading.
- **`streamlit` command fails on Windows:** use `python -m streamlit run ui.py`.
- **Slow answers:** each retrieved chunk is graded with a model call. Lower `k` in `app/graph.py`.

## Limitations and next steps

- Runs locally only, with no login.
- The vector store is a simple local file, suited to small document sets.
- Retrieval quality has not been formally evaluated yet.
- Planned: evaluation set, hybrid search, reranking, Docker.
