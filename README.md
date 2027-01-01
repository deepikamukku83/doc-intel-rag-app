# doc-intel-rag-app
# 📄 AI Document Intelligence & RAG Engine

An interactive **Retrieval-Augmented Generation (RAG)** and structured extraction web application for analyzing multi-page PDFs (such as SLA contracts, vendor agreements, and policy documents). Built to deliver **grounded answers with page-level citations** and exportable risk/compliance summaries.

## 🚀 Live Demo
**[Launch Interactive Web App](PASTE_YOUR_STREAMLIT_URL_HERE)**

*(Upload any multi-page PDF to extract structured clauses into CSV and ask grounded Q&A with exact `[Page X]` citations.)*

---

## 🎯 Business Problem
Manual review of dense contracts, regulatory filings, and SLA documents is slow and error-prone, while generic LLM chatbots risk hallucinating facts without auditability. This application solves both by:
1. **Structuring unstructured text** into a clean, downloadable CSV table tagged by category and risk level.
2. **Grounding Q&A strictly in retrieved PDF chunks** using vector search (`FAISS`) and enforcing **page-level citations** to support **Responsible AI** and verification.

---

## ✨ Key Features
- **Automated Risk & Clause Extraction:** Parses multi-page PDFs and extracts key operational, financial, and compliance terms (`Category`, `Item`, `Summary`, `Risk_Level`, `Page_Ref`) as structured JSON rendered into a downloadable CSV table.
- **Grounded Document Q&A (RAG):** Uses `FAISS` vector similarity search over `all-MiniLM-L6-v2` embeddings to retrieve the top 4 most relevant chunks and answers questions strictly from the document context.
- **Anti-Hallucination & Citations:** Instructs the LLM to cite exact `[Page X]` numbers for every factual claim and explicitly state *"Not found in the uploaded document."* when information is missing.
- **Transparent Source Inspection:** Expandable **View Retrieved Source Chunks** panel showing the exact excerpt and similarity score behind each answer.

---

## 🛠️ Tech Stack
- **PDF Parsing & Chunking:** `PyMuPDF` (`fitz`) with page-number metadata preservation
- **Embeddings & Vector Search:** `sentence-transformers` (`all-MiniLM-L6-v2`), `faiss-cpu`
- **LLM Integration:** Google Gemini API (`google-genai`, `gemini-3.5-flash-lite`)
- **Web App & Deployment:** `Streamlit`, Streamlit Community Cloud (API keys secured via Streamlit Secrets)

---

## 📁 Project Structure
```text
doc-intel-rag-app/
├── app.py               # Streamlit UI, PyMuPDF parser, FAISS index, Gemini RAG pipeline
├── requirements.txt     # Dependencies for deployment
└── README.md
```
##Author
```
**Deepika Mukku**
