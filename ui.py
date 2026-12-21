import json
import uuid

import requests
import streamlit as st

API = "http://localhost:8000"
st.title("SecureDocs Agent")

if "thread" not in st.query_params:
    st.query_params["thread"] = str(uuid.uuid4())
thread = st.query_params["thread"]

with st.sidebar:
    pdf = st.file_uploader("Upload a PDF", type="pdf")
    if pdf and st.button("Index it"):
        r = requests.post(f"{API}/upload", files={"file": (pdf.name, pdf.getvalue())})
        r.raise_for_status()
        st.success(f"Indexed {r.json()['chunks']} chunks")
    if st.button("New chat"):
        st.query_params["thread"] = str(uuid.uuid4())
        st.rerun()
    st.subheader("Chats")
    for c in requests.get(f"{API}/conversations").json():
        kind = "primary" if c["id"] == thread else "secondary"
        if st.button(c["title"], key=c["id"], type=kind):
            st.query_params["thread"] = c["id"]
            st.rerun()

for m in requests.get(f"{API}/history/{thread}").json():
    st.chat_message(m["role"]).write(m["content"])


def tokens(question, status):
    body = {"thread_id": thread, "question": question}
    with requests.post(f"{API}/chat", json=body, stream=True) as r:
        r.raise_for_status()
        r.encoding = "utf-8"
        for line in r.iter_lines(decode_unicode=True):
            if line.startswith("data: "):
                event = json.loads(line[6:])
                if "token" in event:
                    yield event["token"]
                else:
                    status.caption(f"Done: {event['status']}")


@st.cache_resource
def whisper():
    from faster_whisper import WhisperModel
    return WhisperModel("base", device="cpu", compute_type="int8")


st.session_state.setdefault("mic", 0)
typed = st.chat_input("Ask about your documents")
audio = st.audio_input("Or ask by voice", key=f"mic{st.session_state.mic}")
question = typed
if audio and not typed:
    import wave
    import numpy as np

    with wave.open(audio) as w:
        rate, channels = w.getframerate(), w.getnchannels()
        data = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
    samples = data.reshape(-1, channels).mean(axis=1).astype(np.float32) / 32768
    if rate != 16000:
        t = np.arange(int(len(samples) * 16000 / rate)) / 16000
        samples = np.interp(t, np.arange(len(samples)) / rate, samples).astype(np.float32)
    segments, _ = whisper().transcribe(samples)
    question = " ".join(s.text.strip() for s in segments)
    st.session_state.mic += 1

if question:
    st.chat_message("user").write(question)
    with st.chat_message("assistant"):
        status = st.empty()
        st.write_stream(tokens(question, status))
    st.rerun()

