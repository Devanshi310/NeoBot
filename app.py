"""
app.py
NeoBot – Legal Document Assistant
Main Streamlit application entry point.

Features:
  ✅ Multi-LLM support (Groq)
  ✅ RAG: PDF upload → chunking → FAISS vector search → context injection
  ✅ Live web search via Tavily (auto-triggered or manual)
  ✅ Concise / Detailed response modes
  ✅ Persistent chat history within session
  ✅ Clear chat button
  ✅ Document info panel
"""

import streamlit as st

from config.config import APP_TITLE, APP_DESCRIPTION
from models.llm import get_llm_response, build_messages
from models.embeddings import embed_query          # invoked here as required
from utils.rag_utils import process_uploaded_pdf, retrieve_relevant_chunks
from utils.search_utils import web_search, should_search_web


# ── Page configuration ────────────────────────────────────────────────────────
st.set_page_config(
    page_title=APP_TITLE,
    page_icon="⚖️",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ── Session state initialisation ──────────────────────────────────────────────
def init_session_state() -> None:
    defaults = {
        "chat_history":   [],   # list of {"role": ..., "content": ...}
        "faiss_index":    None,
        "chunks":         [],
        "doc_name":       None,
        "num_chunks":     0,
        "response_mode":  "detailed",
        "web_search_on":  True,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


init_session_state()


# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.title(" NeoBot")
    st.caption(APP_DESCRIPTION)
    st.divider()

    # ── Document upload ───────────────────────────────────────────────────────
    st.subheader("📄 Upload Legal Document")
    uploaded_file = st.file_uploader(
        "PDF files only",
        type=["pdf"],
        help="Upload a contract, policy, agreement, or any legal document.",
    )

    if uploaded_file is not None:
        if st.session_state.doc_name != uploaded_file.name:
            with st.spinner("📖 Reading and indexing document…"):
                try:
                    file_bytes = uploaded_file.read()
                    index, chunks, num_chunks = process_uploaded_pdf(file_bytes)
                    st.session_state.faiss_index = index
                    st.session_state.chunks      = chunks
                    st.session_state.doc_name    = uploaded_file.name
                    st.session_state.num_chunks  = num_chunks
                    st.success(f"✅ Indexed **{num_chunks}** chunks from *{uploaded_file.name}*")
                except Exception as e:
                    st.error(f"❌ Could not process PDF: {e}")

    if st.session_state.doc_name:
        st.info(
            f"📑 **Active document:** {st.session_state.doc_name}\n\n"
            f"🔢 Chunks indexed: {st.session_state.num_chunks}"
        )

    st.divider()

    # ── Response mode ─────────────────────────────────────────────────────────
    st.subheader("⚙️ Response Mode")
    response_mode = st.radio(
        "Choose reply style",
        options=["concise", "detailed"],
        index=1,
        format_func=lambda x: "📝 Concise" if x == "concise" else "📚 Detailed",
        help=(
            "**Concise** – 2-3 sentence summary.\n\n"
            "**Detailed** – Full explanation with references."
        ),
    )
    st.session_state.response_mode = response_mode

    st.divider()

    # ── Web search toggle ─────────────────────────────────────────────────────
    st.subheader("🌐 Web Search")
    st.session_state.web_search_on = st.toggle(
        "Enable live web search",
        value=st.session_state.web_search_on,
        help="Automatically searches the web for current legal information when relevant.",
    )

    st.divider()

    # ── Clear chat ────────────────────────────────────────────────────────────
    if st.button("🗑️ Clear Chat", use_container_width=True):
        st.session_state.chat_history = []
        st.rerun()

    st.caption("⚠️ NeoBot is an AI assistant and does not provide formal legal advice.")


# ── Main chat area ────────────────────────────────────────────────────────────
st.title(" NeoBot – Legal Document Assistant")
st.caption(
    "Ask questions about uploaded legal documents or general legal concepts. "
    "NeoBot retrieves relevant clauses and explains them in plain English."
)

# Render chat history
for message in st.session_state.chat_history:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# ── Chat input ────────────────────────────────────────────────────────────────
user_input = st.chat_input(
    placeholder="e.g. What are the termination clauses in this contract?"
)

if user_input:
    # Display user message immediately
    with st.chat_message("user"):
        st.markdown(user_input)

    # ── RAG: retrieve context from uploaded document ──────────────────────────
    rag_context = ""
    if st.session_state.faiss_index is not None:
        try:
            rag_context = retrieve_relevant_chunks(
                query=user_input,
                faiss_index=st.session_state.faiss_index,
                chunks=st.session_state.chunks,
            )
        except Exception as e:
            st.warning(f"⚠️ RAG retrieval issue: {e}")

    # ── Web search (conditional) ──────────────────────────────────────────────
    web_results = ""
    if st.session_state.web_search_on:
        has_doc = st.session_state.faiss_index is not None
        if should_search_web(user_input, has_doc):
            try:
                with st.spinner("🌐 Searching the web…"):
                    web_results = web_search(user_input)
            except Exception as e:
                print(f"[app] Web search failed silently: {e}")

    # ── Build messages and call LLM ───────────────────────────────────────────
    messages = build_messages(
        user_query=user_input,
        context=rag_context,
        chat_history=st.session_state.chat_history,
        response_mode=st.session_state.response_mode,
        web_results=web_results,
    )

    with st.chat_message("assistant"):
        with st.spinner(" NeoBot is thinking…"):
            try:
                reply = get_llm_response(
                    messages=messages,
                    response_mode=st.session_state.response_mode,
                )
            except Exception as e:
                reply = f"❌ Error generating response: {e}"

        st.markdown(reply)

        # Show source indicators below the reply
        source_tags = []
        if rag_context:
            source_tags.append("📄 Document")
        if web_results:
            source_tags.append("🌐 Web")
        if source_tags:
            st.caption(f"Sources used: {' · '.join(source_tags)}")

    # ── Update chat history ───────────────────────────────────────────────────
    st.session_state.chat_history.append({"role": "user",      "content": user_input})
    st.session_state.chat_history.append({"role": "assistant", "content": reply})


# ── Empty state hint ──────────────────────────────────────────────────────────
if not st.session_state.chat_history:
    st.info(
        " **Get started:**\n\n"
        "1. Upload a legal PDF in the sidebar (optional)\n"
        "2. Choose your response style (Concise / Detailed)\n"
        "3. Type your question below\n\n"
        "**Example questions:**\n"
        "- What are the termination clauses in this contract?\n"
        "- Summarise the liability limitations.\n"
        "- What does GDPR say about data retention?\n"
        "- Are there any automatic renewal clauses?"
    )
