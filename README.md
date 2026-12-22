# SecureDocs Agent
RAG chatbot that answers questions from PDFs, with voice input and saved chats.

Built with LangGraph, LangChain, Ollama, SQLite, FastAPI, Streamlit and Whisper.

## Run
    ollama pull llama3.2
    ollama pull nomic-embed-text
    pip install -r requirements.txt
    uvicorn app.api:app
    python -m streamlit run ui.py


