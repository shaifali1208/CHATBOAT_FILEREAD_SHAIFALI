"""Chatbot UI for a local Ollama model, with document Q&A (RAG), context trimming and stats.

Run:  streamlit run chatbot.py
Needs: pip install streamlit requests pypdf
"""
import io
import json
import math
import re
import time
from collections import Counter
from datetime import date
from pathlib import Path

import requests
import streamlit as st
from pypdf import PdfReader

OLLAMA_URL = "http://localhost:11434"
DEFAULT_MODEL = "qwen2.5-coder:3b"
DEFAULT_SYSTEM = (
    "You are a friendly, helpful assistant. Answer clearly and briefly. "
    "Always reply in the same language the user writes in. "
    "If the user writes in English, reply in English."
)
CHUNK_WORDS = 180      # size of each document piece
CHUNK_OVERLAP = 30     # words shared between neighbouring pieces
REPLY_RESERVE = 512    # tokens kept free for the model's answer
CHAT_DIR = Path(__file__).parent / "chats"   # saved conversations live here

st.set_page_config(page_title="My Chatbot", page_icon="💬")
st.title("💬 My Chatbot")


# ---------- Ollama helpers ----------
def installed_models():
    try:
        r = requests.get(f"{OLLAMA_URL}/api/tags", timeout=5)
        r.raise_for_status()
        return [m["name"] for m in r.json().get("models", [])]
    except requests.RequestException:
        return []


def stream_reply(model, messages, temperature, num_ctx, stats):
    """Yield the reply piece by piece. Timing numbers from Ollama are put in `stats`."""
    with requests.post(
        f"{OLLAMA_URL}/api/chat",
        json={
            "model": model,
            "messages": messages,
            "stream": True,
            "options": {"temperature": temperature, "num_ctx": num_ctx},
        },
        stream=True,
        timeout=600,
    ) as r:
        r.raise_for_status()
        for line in r.iter_lines():
            if not line:
                continue
            data = json.loads(line)
            if "error" in data:
                raise RuntimeError(data["error"])
            if data.get("done"):
                stats.update(
                    prompt_tokens=data.get("prompt_eval_count", 0),
                    reply_tokens=data.get("eval_count", 0),
                    seconds=data.get("eval_duration", 0) / 1e9,
                )
            yield data.get("message", {}).get("content", "")


# ---------- context trimming ----------
def estimate_tokens(text):
    """Rough guess (about 4 characters per token); good enough for budgeting."""
    return len(text) // 4 + 4


def trim_history(history, budget):
    """Keep the newest messages that fit in `budget` tokens. The latest message is always kept."""
    kept, used = [], 0
    for m in reversed(history):
        cost = estimate_tokens(m["content"])
        if kept and used + cost > budget:
            break
        kept.append(m)
        used += cost
    kept.reverse()
    return kept


# ---------- saved chats ----------
def new_chat():
    st.session_state.messages = []
    st.session_state.chat_id = time.strftime("%Y%m%d-%H%M%S")


def save_chat():
    msgs = st.session_state.messages
    if not msgs:
        return
    CHAT_DIR.mkdir(exist_ok=True)
    title = next((m["content"] for m in msgs if m["role"] == "user"), "Chat")[:40]
    (CHAT_DIR / f"{st.session_state.chat_id}.json").write_text(
        json.dumps({"title": title, "messages": msgs}, ensure_ascii=False), encoding="utf-8"
    )


def load_chat(chat_id):
    data = json.loads((CHAT_DIR / f"{chat_id}.json").read_text(encoding="utf-8"))
    st.session_state.messages = data["messages"]
    st.session_state.chat_id = chat_id


def delete_chat(chat_id):
    (CHAT_DIR / f"{chat_id}.json").unlink(missing_ok=True)


def saved_chats():
    """[(id, title)], newest first."""
    out = []
    for f in sorted(CHAT_DIR.glob("*.json"), reverse=True):
        try:
            out.append((f.stem, json.loads(f.read_text(encoding="utf-8"))["title"]))
        except (OSError, ValueError, KeyError):
            pass  # skip a damaged file instead of crashing the app
    return out


# a refreshed page starts with an empty session, so reopen the latest saved chat
if "messages" not in st.session_state:
    new_chat()
    latest = saved_chats()
    if latest:
        load_chat(latest[0][0])


# ---------- documents: read, split, search ----------
def tokenize(text):
    return re.findall(r"\w+", text.lower())


@st.cache_data(show_spinner="Reading document...")
def load_chunks(name, data):
    """Return a list of text pieces from an uploaded pdf / txt / md file."""
    if name.lower().endswith(".pdf"):
        reader = PdfReader(io.BytesIO(data))
        text = "\n".join(page.extract_text() or "" for page in reader.pages)
    else:
        text = data.decode("utf-8", errors="ignore")
    words = text.split()
    step = CHUNK_WORDS - CHUNK_OVERLAP
    return [" ".join(words[i:i + CHUNK_WORDS]) for i in range(0, len(words), step)]


def search(question, chunks, k=4):
    """BM25 keyword search. chunks is a list of (source, text). Returns the best k."""
    q_terms = set(tokenize(question))
    docs = [Counter(tokenize(text)) for _, text in chunks]
    if not q_terms or not docs:
        return []
    avg_len = sum(sum(d.values()) for d in docs) / len(docs) or 1
    scored = []
    for (source, text), d in zip(chunks, docs):
        length = sum(d.values())
        score = 0.0
        for t in q_terms:
            tf = d.get(t, 0)
            if not tf:
                continue
            df = sum(1 for other in docs if t in other)
            idf = math.log(1 + (len(docs) - df + 0.5) / (df + 0.5))
            score += idf * tf * 2.5 / (tf + 1.5 * (0.25 + 0.75 * length / avg_len))
        if score > 0:
            scored.append((score, source, text))
    scored.sort(reverse=True)
    return [(s, t) for _, s, t in scored[:k]]


# ---------- sidebar settings ----------
models = installed_models()
with st.sidebar:
    st.header("Settings")
    if models:
        index = models.index(DEFAULT_MODEL) if DEFAULT_MODEL in models else 0
        model = st.selectbox("Model", models, index=index)
    else:
        model = st.text_input("Model", DEFAULT_MODEL)
        st.warning("Ollama not reachable. Open the Ollama app and refresh this page.")
    system_prompt = st.text_area("System prompt (bot ki personality)", DEFAULT_SYSTEM, height=140)
    temperature = st.slider("Creativity (temperature)", 0.0, 1.5, 0.5, 0.1)
    num_ctx = st.select_slider(
        "Context window (tokens)", [2048, 4096, 8192, 16384, 32768], value=4096,
        help="How much the model can read at once. Older messages are dropped when it is full. "
             "Bigger uses more memory and is slower.",
    )

    st.header("Documents")
    files = st.file_uploader(
        "Ask questions about your files", type=["pdf", "txt", "md"], accept_multiple_files=True
    )
    use_docs = st.toggle("Use documents in answers", value=True)

    st.header("Chats")
    c1, c2 = st.columns(2)
    if c1.button("➕ New chat", use_container_width=True):
        new_chat()
        st.rerun()
    if c2.button("Clear chat", use_container_width=True):
        delete_chat(st.session_state.chat_id)   # otherwise a refresh would bring it back
        new_chat()
        st.rerun()
    for cid, title in saved_chats():
        a, b = st.columns([5, 1])
        label = ("● " if cid == st.session_state.chat_id else "") + title
        if a.button(label, key=f"load-{cid}", use_container_width=True):
            load_chat(cid)
            st.rerun()
        if b.button("🗑", key=f"del-{cid}"):
            delete_chat(cid)
            if cid == st.session_state.chat_id:
                new_chat()
            st.rerun()

# all pieces of all uploaded files
doc_chunks = []
for f in files:
    try:
        doc_chunks += [(f.name, c) for c in load_chunks(f.name, f.getvalue())]
    except Exception as e:  # bad / encrypted pdf etc.
        st.sidebar.error(f"Could not read {f.name}: {e}")
if files:
    st.sidebar.caption(f"{len(files)} file(s), {len(doc_chunks)} pieces indexed.")

def show_stats(s):
    if s:
        speed = s["reply_tokens"] / s["seconds"] if s["seconds"] else 0
        st.caption(
            f"⚡ {speed:.1f} tokens/s · {s['reply_tokens']} reply tokens · "
            f"{s['prompt_tokens']} prompt tokens · {s['dropped']} old message(s) dropped"
        )


# ---- show history ----
for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        if m.get("sources"):
            with st.expander("Sources used"):
                for src, text in m["sources"]:
                    st.markdown(f"**{src}**")
                    st.text(text)
        show_stats(m.get("stats"))

# ---- new message ----
if prompt := st.chat_input("Ask me anything..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # system prompt + today's date + the best matching pieces of the uploaded files
    today = date.today().strftime("%A, %d %B %Y")
    system_text = f"{system_prompt}\nToday's date is {today}."
    sources = []
    if use_docs and doc_chunks:
        hits = search(prompt, doc_chunks)
        sources = [(src, text) for src, text in hits]
        if sources:
            context = "\n\n".join(f"[{src}]\n{text}" for src, text in sources)
            system_text += (
                "\n\nUse these excerpts from the user's documents when they are relevant, "
                "and say which file you used. If the answer is not in them, say so.\n\n" + context
            )

    # only send as much history as fits in the context window
    history = [{"role": m["role"], "content": m["content"]} for m in st.session_state.messages]
    budget = num_ctx - REPLY_RESERVE - estimate_tokens(system_text)
    sent = trim_history(history, max(budget, 256))
    dropped = len(history) - len(sent)
    payload = [{"role": "system", "content": system_text}] + sent

    stats = {}
    with st.chat_message("assistant"):
        try:
            reply = st.write_stream(stream_reply(model, payload, temperature, num_ctx, stats))
        except (requests.RequestException, RuntimeError) as e:
            reply = f"Error: {e}\n\nCheck that the Ollama app is running and the model name is right."
            st.error(reply)
        if sources:
            with st.expander("Sources used"):
                for src, text in sources:
                    st.markdown(f"**{src}**")
                    st.text(text)
        if stats:
            stats["dropped"] = dropped
            show_stats(stats)
    st.session_state.messages.append(
        {"role": "assistant", "content": reply, "sources": sources, "stats": stats or None}
    )
    save_chat()
    st.rerun()   # refresh the sidebar list so the new chat shows up
