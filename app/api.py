import json
import sqlite3
from pathlib import Path

from fastapi import FastAPI, HTTPException, UploadFile
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from app.graph import graph, llm
from app.ingest import ingest_pdf

app = FastAPI(title="SecureDocs Agent")


def run(sql, args=()):
    con = sqlite3.connect("data/app.db")
    try:
        with con:
            return con.execute(sql, args).fetchall()
    finally:
        con.close()


run("CREATE TABLE IF NOT EXISTS conversations "
    "(id TEXT PRIMARY KEY, title TEXT, created TIMESTAMP DEFAULT CURRENT_TIMESTAMP)")


def add_chat(thread_id, message):
    title = " ".join(message.split())[:40] or "New chat"
    run("INSERT OR IGNORE INTO conversations (id, title) VALUES (?, ?)", (thread_id, title))


def get_messages(thread_id):
    state = graph.get_state({"configurable": {"thread_id": thread_id}})
    return state.values.get("messages", [])


# List chats that were saved before this table existed
graph.checkpointer.setup()
old = sqlite3.connect("data/chats.db")
for (tid,) in old.execute("SELECT DISTINCT thread_id FROM checkpoints").fetchall():
    msgs = get_messages(tid)
    if msgs:
        add_chat(tid, msgs[0].content)
old.close()


class Ask(BaseModel):
    thread_id: str
    question: str


@app.post("/upload")
def upload(file: UploadFile):
    name = Path(file.filename).name
    if not name.lower().endswith(".pdf"):
        raise HTTPException(400, "Only PDF files are supported")
    path = Path("data/uploads") / name
    path.write_bytes(file.file.read())
    return {"chunks": ingest_pdf(path)}


@app.post("/chat")
def chat(body: Ask):
    add_chat(body.thread_id, body.question)
    run("UPDATE conversations SET created = strftime('%Y-%m-%d %H:%M:%f','now') WHERE id = ?", (body.thread_id,))

    def events():
        config = {"configurable": {"thread_id": body.thread_id}}
        inputs = {"messages": [("user", body.question)]}
        for mode, data in graph.stream(inputs, config, stream_mode=["updates", "messages"]):
            if mode == "updates":
                yield f"data: {json.dumps({'status': next(iter(data))})}\n\n"
            elif data[1]["langgraph_node"] == "generate":
                yield f"data: {json.dumps({'token': data[0].content})}\n\n"
        msgs = get_messages(body.thread_id)
        if len(msgs) == 2:
            title = llm.invoke("Name the main topic of the question in 1 to 3 words. Example: what is backpropagation = Backpropagation. Reply with the topic only.\n"
                               f"Question: {msgs[0].content}").content
            title = title.strip().strip('"')[:50]
            if title:
                run("UPDATE conversations SET title = ? WHERE id = ?", (title, body.thread_id))

    return StreamingResponse(events(), media_type="text/event-stream")


@app.get("/conversations")
def conversations():
    rows = run("SELECT id, title FROM conversations ORDER BY created DESC, rowid DESC")
    c = sqlite3.connect("data/chats.db")
    last = dict(c.execute("SELECT thread_id, MAX(checkpoint_id) FROM checkpoints GROUP BY thread_id"))
    c.close()
    rows.sort(key=lambda r: last.get(r[0], "~"), reverse=True)
    return [{"id": i, "title": t} for i, t in rows]


@app.get("/history/{thread_id}")
def history(thread_id: str):
    return [{"role": "user" if m.type == "human" else "assistant", "content": m.content}
            for m in get_messages(thread_id)]



