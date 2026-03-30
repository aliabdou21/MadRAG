"""
rag_engine.py
Core RAG logic:
  - Document ingestion (PDF + TXT)
  - HuggingFace embeddings (free, local)
  - FAISS vector store
  - Groq LLM (free tier, Llama 3)
  - LangChain orchestration
"""

import os
import tempfile
from typing import List, Dict

from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain.schema import Document
from langchain_groq import ChatGroq
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate


SYSTEM_PROMPT = PromptTemplate(
    input_variables=["context", "question"],
    template="""You are MedRAG, a clinical document assistant. Answer the question using ONLY the provided context.
If the answer is not in the context, say: "I don't have enough information in the uploaded documents to answer that."
Be concise, accurate, and cite specific details from the context when possible.

Context:
{context}

Question: {question}

Answer:"""
)

DEMO_TEXT = """
CLINICAL SUMMARY: Type 2 Diabetes Management

Metformin is the first-line pharmacological treatment for type 2 diabetes in most patients.
It works by decreasing hepatic glucose production and improving insulin sensitivity.

Contraindications for Metformin:
- eGFR below 30 mL/min/1.73m² (renal impairment)
- Active or progressive liver disease
- Acute or chronic metabolic acidosis
- History of lactic acidosis

Common side effects include gastrointestinal symptoms such as nausea, vomiting, and diarrhea,
which can be reduced by taking the medication with food or using extended-release formulations.

SGLT2 inhibitors (e.g., empagliflozin, dapagliflozin) are increasingly used as add-on therapy
and have shown cardiovascular and renal protective benefits in clinical trials.

GLP-1 receptor agonists (e.g., semaglutide, liraglutide) promote weight loss and reduce
cardiovascular risk. They are now recommended early in patients with established CV disease.

HbA1c Targets:
- General: < 7.0%
- Elderly/complex patients: < 8.0%
- Pregnancy: < 6.0%

Monitoring: HbA1c every 3 months until stable, then every 6 months.
Renal function should be monitored annually or more frequently if impaired.

---

CLINICAL SUMMARY: Hypertension Management

Blood pressure targets:
- General population: < 130/80 mmHg
- High cardiovascular risk: < 130/80 mmHg
- Elderly (>65): < 130/80 mmHg if tolerated

First-line agents:
1. ACE inhibitors (e.g., lisinopril, ramipril)
2. ARBs (e.g., losartan, valsartan) — preferred in ACE inhibitor intolerant patients
3. Calcium channel blockers (e.g., amlodipine)
4. Thiazide diuretics (e.g., hydrochlorothiazide)

ACE inhibitor contraindications:
- Pregnancy (teratogenic — can cause fetal renal damage)
- Bilateral renal artery stenosis
- History of angioedema with ACE inhibitor

Beta blockers are not first-line but are indicated when hypertension co-exists with:
- Heart failure with reduced ejection fraction
- Post-myocardial infarction
- Certain arrhythmias

Lifestyle modifications: Weight reduction (5-10 kg can reduce BP by 5-20 mmHg),
DASH diet, sodium restriction (<2.3g/day), aerobic exercise 30 min/day most days,
limit alcohol, smoking cessation.
"""


class RAGEngine:
    def __init__(self, groq_api_key: str):
        self.groq_api_key = groq_api_key
        self.vectorstore = None

        # Free local embeddings — no API key needed
        self.embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2",
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True}
        )

        # Groq LLM — free tier
        self.llm = ChatGroq(
            api_key=groq_api_key,
            model_name="llama3-8b-8192",
            temperature=0.1,
            max_tokens=1024
        )

        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=600,
            chunk_overlap=100,
            separators=["\n\n", "\n", ". ", " ", ""]
        )

    def _load_pdf(self, file) -> List[Document]:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            tmp.write(file.read())
            tmp_path = tmp.name
        loader = PyPDFLoader(tmp_path)
        docs = loader.load()
        os.unlink(tmp_path)
        for doc in docs:
            doc.metadata["source"] = file.name
        return docs

    def _load_txt(self, file) -> List[Document]:
        content = file.read().decode("utf-8")
        return [Document(page_content=content, metadata={"source": file.name})]

    def ingest_files(self, uploaded_files) -> None:
        all_docs = []
        for f in uploaded_files:
            if f.name.endswith(".pdf"):
                all_docs.extend(self._load_pdf(f))
            elif f.name.endswith(".txt"):
                all_docs.extend(self._load_txt(f))

        chunks = self.splitter.split_documents(all_docs)
        self.vectorstore = FAISS.from_documents(chunks, self.embeddings)

    def ingest_demo(self) -> None:
        doc = Document(
            page_content=DEMO_TEXT,
            metadata={"source": "clinical_summary_demo.txt"}
        )
        chunks = self.splitter.split_documents([doc])
        self.vectorstore = FAISS.from_documents(chunks, self.embeddings)

    def query(self, question: str) -> Dict:
        if not self.vectorstore:
            raise ValueError("No documents loaded. Please ingest files first.")

        retriever = self.vectorstore.as_retriever(
            search_type="similarity",
            search_kwargs={"k": 4}
        )

        chain = RetrievalQA.from_chain_type(
            llm=self.llm,
            chain_type="stuff",
            retriever=retriever,
            return_source_documents=True,
            chain_type_kwargs={"prompt": SYSTEM_PROMPT}
        )

        result = chain.invoke({"query": question})

        # Deduplicate source names
        sources = list({
            doc.metadata.get("source", "Unknown")
            for doc in result.get("source_documents", [])
        })

        return {
            "answer": result["result"],
            "sources": sources
        }
