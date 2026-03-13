# ⚖️ LexBot – Legal Document Assistant

An intelligent chatbot that helps users understand legal documents in plain English.
Upload a contract, policy, or agreement — ask questions — get clear answers.

---

## Features

| Feature | Details |
|---|---|
| 📄 **RAG** | Upload PDFs → chunked → FAISS vector search → context injected into LLM |
| 🌐 **Web Search** | Auto-triggered via Tavily for current legal info (GDPR, case law, etc.) |
| ⚙️ **Response Modes** | Toggle between **Concise** (2-3 sentences) and **Detailed** (full explanation) |
| 💬 **Chat History** | Full conversation memory within the session |
| 🔒 **Secure Keys** | All API keys loaded from environment variables, never hardcoded |

---

## Project Structure

```
project/
├── config/
│   └── config.py        ← API keys, model settings (loaded from env vars)
├── models/
│   ├── llm.py           ← Groq LLM wrapper + message builder
│   └── embeddings.py    ← Sentence-transformer embedding model
├── utils/
│   ├── rag_utils.py     ← PDF extraction, chunking, FAISS indexing + retrieval
│   └── search_utils.py  ← Tavily web search integration
├── app.py               ← Main Streamlit UI
├── requirements.txt
├── .env.example
└── README.md
```

---

## Setup & Run Locally

### 1. Clone the repo
```bash
git clone <your-repo-url>
cd project
```

### 2. Create virtual environment
```bash
python -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Set API keys
```bash
cp .env.example .env
# Edit .env and add your keys
```

Or export directly:
```bash
export GROQ_API_KEY="your_key_here"
export TAVILY_API_KEY="your_key_here"   # optional
```

### 5. Run the app
```bash
streamlit run app.py
```

---

## Deployment (Streamlit Cloud)

1. Push your code to a **public GitHub repo** (without `.env`)
2. Go to [streamlit.io/cloud](https://streamlit.io/cloud) → New App
3. Select your repo and set `app.py` as the entry point
4. Add secrets in **Settings → Secrets**:
```toml
GROQ_API_KEY = "your_key"
TAVILY_API_KEY = "your_key"
```

---

## API Keys

| Service | Free Tier | Link |
|---|---|---|
| Groq | ✅ Yes | [console.groq.com](https://console.groq.com) |
| Tavily | ✅ Yes (1000 searches/month) | [app.tavily.com](https://app.tavily.com) |

---

## Disclaimer

LexBot is an AI assistant for informational purposes only.
It does not provide formal legal advice. Always consult a qualified lawyer for legal decisions.
