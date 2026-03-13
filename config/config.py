import os

# ── LLM ──────────────────────────────────────────────────────────────────────
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")   # fast + free

# ── Web Search (Tavily) ───────────────────────────────────────────────────────
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY", "")

# ── RAG settings ──────────────────────────────────────────────────────────────
EMBEDDING_MODEL  = "all-MiniLM-L6-v2"   # local, no API key needed
CHUNK_SIZE       = 500                   # characters per chunk
CHUNK_OVERLAP    = 100
TOP_K_RESULTS    = 4                     # chunks to retrieve per query

# ── Response modes ────────────────────────────────────────────────────────────
CONCISE_INSTRUCTION  = "Reply in 2-3 sentences. Be direct and precise."
DETAILED_INSTRUCTION = (
    "Provide a thorough, well-structured answer. "
    "Use headings or bullet points where helpful. "
    "Cite the relevant document sections when possible."
)

# ── App metadata ──────────────────────────────────────────────────────────────
APP_TITLE       = "LexBot – Legal Document Assistant"
APP_DESCRIPTION = (
    "Upload legal documents (contracts, policies, agreements) "
    "and ask questions in plain English. LexBot retrieves the "
    "relevant clauses and explains them clearly."
)
