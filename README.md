# My Chatbot

A Streamlit chat UI for a local [Ollama](https://ollama.com) model.

## Features
- Streaming replies, editable system prompt, temperature slider
- Ask questions about your own PDF / TXT / MD files (keyword-search RAG, shows sources)
- Context-window trimming and tokens/second stats
- Chats are saved to a local `chats/` folder and reopened after a refresh

## Setup
1. Install Ollama and pull a model: `ollama pull qwen2.5-coder:3b`
2. Install dependencies:
   ```
   python -m venv .venv
   .venv\Scripts\activate        # Windows  (Mac/Linux: source .venv/bin/activate)
   pip install -r requirements.txt
   ```
3. Run: `streamlit run chatbot.py`

Make sure the Ollama app is running before you start. Saved chats stay on your own computer and are not shared through git.
