# 🧬 MedRAG – Clinical Document Assistant
### A RAG-powered chatbot for querying medical documents | Portfolio Project by Ali Abdou

---

## What This Project Does

MedRAG is a Retrieval-Augmented Generation (RAG) application that lets you upload PDF or text documents and ask natural language questions about them. The system retrieves the most relevant chunks from your documents and uses an LLM to generate accurate, grounded answers — citing only what's in your documents.

**Healthcare-themed** to complement the Surgical HAbItat senior design project.

---

## Tech Stack

| Layer | Tool | Why |
|-------|------|-----|
| **LLM** | Groq (Llama 3 8B) | Free tier, extremely fast inference |
| **Embeddings** | HuggingFace `all-MiniLM-L6-v2` | Free, runs locally, high quality |
| **Vector Store** | FAISS | Fast local similarity search, no cloud needed |
| **Orchestration** | LangChain | Industry-standard RAG framework |
| **UI** | Streamlit | Fast, clean Python web apps |

---

## Setup Instructions

### Step 1 — Get a Free Groq API Key
1. Go to [console.groq.com](https://console.groq.com)
2. Sign up for a free account
3. Navigate to **API Keys** → **Create API Key**
4. Copy your key (starts with `gsk_`)

### Step 2 — Clone & Install

```bash
# Clone the repo
git clone https://github.com/YOUR_USERNAME/medrag-chatbot.git
cd medrag-chatbot

# Create a virtual environment (recommended)
python -m venv venv
source venv/bin/activate        # Mac/Linux
venv\Scripts\activate           # Windows

# Install dependencies
pip install -r requirements.txt
```

> ⚠️ First run will download the HuggingFace embedding model (~90MB). This only happens once.

### Step 3 — Run the App

```bash
streamlit run app.py
```

The app will open at `http://localhost:8501`

---

## How to Use

1. **Enter your Groq API key** in the sidebar
2. **Upload documents** (PDF or TXT) — medical notes, research papers, anything
3. Click **"Build Knowledge Base"** — this chunks your docs and builds the FAISS vector index
4. **Ask questions** in the chat input
5. Answers will cite which documents they came from

### Try the Demo
No documents? Click **"Load Sample Medical Text"** in the sidebar to load built-in clinical summaries on diabetes and hypertension management.

Sample questions to try:
- *"What are the contraindications for Metformin?"*
- *"What is the HbA1c target for elderly patients?"*
- *"When should beta blockers be used for hypertension?"*

---

## Project Structure

```
medrag-chatbot/
├── app.py              # Streamlit UI
├── rag_engine.py       # Core RAG logic (ingest, embed, retrieve, generate)
├── requirements.txt    # Python dependencies
└── README.md
```

---

## Architecture Overview

```
User Question
      │
      ▼
[Query Embedding]          ← HuggingFace all-MiniLM-L6-v2
      │
      ▼
[FAISS Vector Search]      ← Top-4 most similar chunks retrieved
      │
      ▼
[Prompt Assembly]          ← Question + retrieved context
      │
      ▼
[Groq LLM (Llama 3)]       ← Generates grounded answer
      │
      ▼
[Answer + Source Citations]
```

---

## Skills Demonstrated

- **RAG pipeline design** — chunking strategy, embedding selection, retrieval tuning
- **LangChain** — RetrievalQA chain, custom prompts, document loaders
- **Vector databases** — FAISS indexing and similarity search
- **LLM integration** — Groq API, prompt engineering for grounded responses
- **Python** — clean, modular architecture across multiple files
- **Streamlit** — production-quality UI with session state management
- **Data governance** — answers grounded only in provided documents (no hallucination)

---

## Future Improvements

- [ ] Add persistent vector store (save/load index between sessions)
- [ ] Support DOCX and CSV uploads
- [ ] Add conversation memory for multi-turn Q&A
- [ ] Deploy to Streamlit Cloud or HuggingFace Spaces
- [ ] Add HIPAA-aligned audit logging
- [ ] Switch to a reranker model for better retrieval precision

---

## Author

**Ali Abdou** | UCF Data Science '26  
[LinkedIn](https://linkedin.com/in/alim1) · [GitHub](https://github.com/aliabdou21) · [Portfolio](https://alimoh-portfolio.netlify.app)
