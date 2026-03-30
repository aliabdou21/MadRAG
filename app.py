import streamlit as st
import os
from rag_engine import RAGEngine

st.set_page_config(
    page_title="MedRAG – Clinical Document Assistant",
    page_icon="🧬",
    layout="wide"
)

# ── Custom CSS ──────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;600&family=IBM+Plex+Sans:wght@300;400;600&display=swap');

html, body, [class*="css"] {
    font-family: 'IBM Plex Sans', sans-serif;
    background-color: #0a0e1a;
    color: #e2e8f0;
}

.main { background-color: #0a0e1a; }

.stApp { background-color: #0a0e1a; }

h1, h2, h3 {
    font-family: 'IBM Plex Mono', monospace;
    color: #7dd3fc;
}

.hero-title {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 2.4rem;
    font-weight: 600;
    color: #7dd3fc;
    letter-spacing: -0.02em;
    margin-bottom: 0.2rem;
}

.hero-sub {
    font-size: 1rem;
    color: #64748b;
    font-family: 'IBM Plex Mono', monospace;
    margin-bottom: 2rem;
}

.chat-bubble-user {
    background: #1e293b;
    border: 1px solid #334155;
    border-radius: 12px 12px 2px 12px;
    padding: 12px 16px;
    margin: 8px 0;
    max-width: 85%;
    margin-left: auto;
    color: #e2e8f0;
}

.chat-bubble-bot {
    background: #0f172a;
    border: 1px solid #1e3a5f;
    border-left: 3px solid #7dd3fc;
    border-radius: 2px 12px 12px 12px;
    padding: 12px 16px;
    margin: 8px 0;
    max-width: 90%;
    color: #e2e8f0;
}

.source-chip {
    display: inline-block;
    background: #1e293b;
    border: 1px solid #334155;
    border-radius: 6px;
    padding: 3px 10px;
    font-size: 0.75rem;
    font-family: 'IBM Plex Mono', monospace;
    color: #94a3b8;
    margin: 3px 3px 3px 0;
}

.status-badge {
    display: inline-block;
    background: #052e16;
    border: 1px solid #16a34a;
    color: #4ade80;
    border-radius: 99px;
    padding: 2px 12px;
    font-size: 0.75rem;
    font-family: 'IBM Plex Mono', monospace;
}

.stButton > button {
    background: #1e40af;
    color: white;
    border: none;
    border-radius: 8px;
    font-family: 'IBM Plex Mono', monospace;
    font-weight: 600;
    padding: 0.5rem 1.5rem;
    transition: background 0.2s;
}
.stButton > button:hover { background: #2563eb; }

.stTextInput > div > input, .stTextArea textarea {
    background: #1e293b !important;
    border: 1px solid #334155 !important;
    color: #e2e8f0 !important;
    border-radius: 8px !important;
    font-family: 'IBM Plex Sans', sans-serif !important;
}

.sidebar-section {
    background: #0f172a;
    border: 1px solid #1e293b;
    border-radius: 10px;
    padding: 14px;
    margin-bottom: 14px;
}

.stFileUploader {
    background: #0f172a;
    border: 1px dashed #334155;
    border-radius: 10px;
}
</style>
""", unsafe_allow_html=True)

# ── Session State ────────────────────────────────────────────────────────────
if "rag" not in st.session_state:
    st.session_state.rag = None
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "docs_loaded" not in st.session_state:
    st.session_state.docs_loaded = False

# ── Sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown('<div class="hero-title">🧬 MedRAG</div>', unsafe_allow_html=True)
    st.markdown('<div class="hero-sub">// Clinical Document Assistant</div>', unsafe_allow_html=True)

    st.markdown("---")

    # API Key
    st.markdown("### ⚙️ Configuration")
    groq_key = st.text_input(
        "Groq API Key",
        type="password",
        placeholder="gsk_...",
        help="Free at console.groq.com"
    )

    st.markdown("---")

    # File Upload
    st.markdown("### 📄 Upload Documents")
    uploaded_files = st.file_uploader(
        "Upload PDF or TXT files",
        type=["pdf", "txt"],
        accept_multiple_files=True,
        help="Upload medical papers, notes, or any clinical documents"
    )

    if uploaded_files and groq_key:
        if st.button("🚀 Build Knowledge Base", use_container_width=True):
            with st.spinner("Processing documents & building vector index..."):
                try:
                    rag = RAGEngine(groq_api_key=groq_key)
                    rag.ingest_files(uploaded_files)
                    st.session_state.rag = rag
                    st.session_state.docs_loaded = True
                    st.session_state.chat_history = []
                    st.success(f"✅ Indexed {len(uploaded_files)} document(s)!")
                except Exception as e:
                    st.error(f"Error: {str(e)}")
    elif uploaded_files and not groq_key:
        st.warning("⚠️ Enter your Groq API key first.")

    st.markdown("---")

    # Demo mode
    st.markdown("### 🎮 Demo Mode")
    if groq_key:
        if st.button("Load Sample Medical Text", use_container_width=True):
            with st.spinner("Loading demo data..."):
                try:
                    rag = RAGEngine(groq_api_key=groq_key)
                    rag.ingest_demo()
                    st.session_state.rag = rag
                    st.session_state.docs_loaded = True
                    st.session_state.chat_history = []
                    st.success("✅ Demo data loaded!")
                except Exception as e:
                    st.error(f"Error: {str(e)}")

    if st.session_state.docs_loaded:
        st.markdown('<span class="status-badge">● KNOWLEDGE BASE ACTIVE</span>', unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("""
    <div style='font-size:0.75rem; color:#475569; font-family: IBM Plex Mono, monospace;'>
    Stack: LangChain · FAISS · HuggingFace<br>
    LLM: Groq (Llama 3) · Streamlit UI<br><br>
    Built by Ali Abdou
    </div>
    """, unsafe_allow_html=True)

# ── Main Area ────────────────────────────────────────────────────────────────
col1, col2 = st.columns([2, 1])

with col1:
    st.markdown('<div class="hero-title">Clinical Document Assistant</div>', unsafe_allow_html=True)
    st.markdown('<div class="hero-sub">// Ask questions across your uploaded medical documents</div>', unsafe_allow_html=True)

with col2:
    if st.session_state.docs_loaded:
        st.markdown('<br><span class="status-badge">● KNOWLEDGE BASE ACTIVE</span>', unsafe_allow_html=True)

st.markdown("---")

# Chat history
chat_container = st.container()
with chat_container:
    if not st.session_state.chat_history:
        st.markdown("""
        <div style='text-align:center; padding: 3rem 0; color: #334155;'>
            <div style='font-size: 3rem;'>🧬</div>
            <div style='font-family: IBM Plex Mono, monospace; font-size: 0.9rem; margin-top: 1rem;'>
                Upload documents and start asking questions.<br>
                The assistant will answer using only your documents.
            </div>
        </div>
        """, unsafe_allow_html=True)
    else:
        for msg in st.session_state.chat_history:
            if msg["role"] == "user":
                st.markdown(f'<div class="chat-bubble-user">👤 {msg["content"]}</div>', unsafe_allow_html=True)
            else:
                st.markdown(f'<div class="chat-bubble-bot">🧬 {msg["content"]}</div>', unsafe_allow_html=True)
                if msg.get("sources"):
                    sources_html = "".join([f'<span class="source-chip">📄 {s}</span>' for s in msg["sources"]])
                    st.markdown(f'<div style="margin-bottom:8px;">{sources_html}</div>', unsafe_allow_html=True)

# Input
st.markdown("---")
with st.form("chat_form", clear_on_submit=True):
    col_input, col_btn = st.columns([5, 1])
    with col_input:
        user_input = st.text_input(
            "Ask a question",
            placeholder="e.g. What are the contraindications for metformin?",
            label_visibility="collapsed"
        )
    with col_btn:
        submitted = st.form_submit_button("Send →", use_container_width=True)

if submitted and user_input:
    if not st.session_state.docs_loaded:
        st.warning("⚠️ Please upload documents and build the knowledge base first.")
    else:
        st.session_state.chat_history.append({"role": "user", "content": user_input})
        with st.spinner("Searching knowledge base..."):
            try:
                result = st.session_state.rag.query(user_input)
                st.session_state.chat_history.append({
                    "role": "assistant",
                    "content": result["answer"],
                    "sources": result["sources"]
                })
            except Exception as e:
                st.session_state.chat_history.append({
                    "role": "assistant",
                    "content": f"Error: {str(e)}",
                    "sources": []
                })
        st.rerun()
