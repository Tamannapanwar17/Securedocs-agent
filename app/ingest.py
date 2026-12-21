import hashlib
from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_ollama import OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

Path("data/uploads").mkdir(parents=True, exist_ok=True)
STORE = "data/store.json"
embeddings = OllamaEmbeddings(model="nomic-embed-text")
store = (InMemoryVectorStore.load(STORE, embeddings) if Path(STORE).exists()
         else InMemoryVectorStore(embeddings))


def ingest_pdf(path: Path) -> int:
    pages = PyPDFLoader(str(path)).load()
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
    chunks = [c for c in splitter.split_documents(pages) if c.page_content.strip()]
    for c in chunks:
        c.metadata["source"] = path.name
    ids = [hashlib.sha256(f"{path.name}{i}{c.page_content}".encode()).hexdigest()
           for i, c in enumerate(chunks)]
    if chunks:
        store.add_documents(chunks, ids=ids)
        store.dump(STORE)
    return len(chunks)
