import streamlit as st
import fitz  # PyMuPDF
import faiss
import numpy as np
import pandas as pd
import json
import os
from sentence_transformers import SentenceTransformer
from google import genai
from google.genai import types

st.set_page_config(page_title="AI Document Intelligence & RAG", page_icon="📄", layout="wide")

@st.cache_resource
def load_embedder():
    return SentenceTransformer("all-MiniLM-L6-v2")

embedder = load_embedder()

def get_gemini_client():
    api_key = st.secrets.get("GEMINI_API_KEY", os.environ.get("GEMINI_API_KEY", ""))
    if not api_key:
        st.sidebar.warning("Add `GEMINI_API_KEY` in Streamlit Secrets (or paste it below for local testing).")
        api_key = st.sidebar.text_input("Gemini API Key", type="password")
    if not api_key:
        return None
    return genai.Client(api_key=api_key)

def extract_pages_from_pdf(pdf_bytes):
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    pages = []
    for i, page in enumerate(doc):
        text = page.get_text("text").strip()
        if text:
            pages.append({"page": i + 1, "text": text})
    return pages

def chunk_pages(pages, chunk_size=700, overlap=100):
    chunks = []
    for p in pages:
        text = p["text"]
        start = 0
        while start < len(text):
            end = start + chunk_size
            chunk_text = text[start:end].strip()
            if chunk_text:
                chunks.append({"page": p["page"], "text": chunk_text})
            start += chunk_size - overlap
    return chunks

def build_faiss_index(chunks):
    texts = [c["text"] for c in chunks]
    embeddings = embedder.encode(texts, show_progress_bar=False)
    embeddings = np.array(embeddings, dtype="float32")
    faiss.normalize_L2(embeddings)
    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)
    return index

def retrieve_top_k(query, chunks, index, k=4):
    q_emb = embedder.encode([query], show_progress_bar=False)
    q_emb = np.array(q_emb, dtype="float32")
    faiss.normalize_L2(q_emb)
    scores, indices = index.search(q_emb, k)
    results = []
    for idx, score in zip(indices[0], scores[0]):
        if idx < len(chunks):
            results.append({
                "page": chunks[idx]["page"],
                "text": chunks[idx]["text"],
                "score": float(score)
            })
    return results

# --- UI Layout ---
st.title("📄 AI Document Intelligence & RAG Engine")
st.info(
    "**Stack:** PyMuPDF + `all-MiniLM-L6-v2` + FAISS Vector Search + Gemini API  |  "
    "**Focus:** Structured risk/clause extraction & grounded Q&A with **page-level citations**."
)

st.sidebar.header("⚙️ Configuration")
client = get_gemini_client()

st.sidebar.markdown("---")
st.sidebar.markdown("### About this App")
st.sidebar.markdown(
    "Upload any **SLA contract, vendor agreement, policy, or multi-page PDF** to:\n"
    "1. Extract structured risk & compliance fields into a downloadable CSV.\n"
    "2. Ask grounded questions answered **strictly from the document** with `[Page X]` citations.\n\n"
    "🔗 [View Source Code on GitHub](https://github.com/deepikamukku83/doc-intel-rag-app)"
)

uploaded_pdf = st.file_uploader("Upload a PDF document", type=["pdf"])

if uploaded_pdf is None:
    st.markdown(
        "#### 👈 Upload a PDF above to get started.\n"
        "*Tip: Try uploading a sample Service Level Agreement (SLA), vendor contract, terms & conditions PDF, or research paper.*"
    )
    st.stop()

pdf_bytes = uploaded_pdf.read()

with st.spinner("Parsing PDF and building FAISS vector index..."):
    pages = extract_pages_from_pdf(pdf_bytes)
    if not pages:
        st.error("No extractable text found in this PDF (it may be a scanned image).")
        st.stop()
    chunks = chunk_pages(pages)
    index = build_faiss_index(chunks)

st.success(f"Indexed **{len(pages)} pages** into **{len(chunks)} searchable chunks**.")

tab1, tab2 = st.tabs(["📊 Structured Risk & Clause Extraction", "💬 Grounded Document Q&A (RAG)"])

with tab1:
    st.subheader("Automated Structured Extraction")
    st.write("Extracts key operational, financial, and compliance terms into a structured table ready for export.")
    if st.button("🚀 Extract Key Terms & Risk Flags"):
        if client is None:
            st.error("Please configure your Gemini API key first.")
        else:
            with st.spinner("Analyzing document with Gemini..."):
                combined_text = "\n\n".join(
                    [f"[Page {p['page']}]\n{p['text']}" for p in pages[:8]]
                )[:18000]

                prompt = f"""
                You are a risk and compliance analyst. Extract key structured facts from the document below.
                Return ONLY valid JSON as a list of objects, each with these exact keys:
                - "Category" (e.g., Party/Scope, Payment/Penalty, SLA/Delivery, Termination, Compliance/Liability, Other)
                - "Item" (short name of the term or clause)
                - "Summary" (concise factual summary)
                - "Risk_Level" ("Low", "Medium", or "High")
                - "Page_Ref" (e.g., "Page 2")

                Document:
                {combined_text}
                """
                try:
                    response = client.models.generate_content(
                        model="gemini-3.5-flash-lite",
                        contents=prompt,
                        config=types.GenerateContentConfig(response_mime_type="application/json"),
                    )
                    data = json.loads(response.text)
                    df_out = pd.DataFrame(data)
                    st.dataframe(df_out, use_container_width=True)
                    st.download_button(
                        "⬇️ Download Extracted Table (CSV)",
                        data=df_out.to_csv(index=False).encode("utf-8"),
                        file_name="document_risk_summary.csv",
                        mime="text/csv",
                    )
                except Exception as e:
                    st.error(f"Extraction error: {e}")

with tab2:
    st.subheader("Ask Questions with Page-Level Citations")
    query = st.text_input("Ask a question about the uploaded PDF:", placeholder="e.g., What are the termination notice periods or late delivery penalties?")

    if query:
        if client is None:
            st.error("Please configure your Gemini API key first.")
        else:
            with st.spinner("Retrieving relevant sections and generating cited answer..."):
                top_chunks = retrieve_top_k(query, chunks, index, k=4)
                context = "\n\n".join(
                    [f"[Page {c['page']}] (relevance {c['score']:.2f}): {c['text']}" for c in top_chunks]
                )

                rag_prompt = f"""
                Answer the user's question using ONLY the provided context excerpts.
                Cite exact page numbers in brackets like [Page 3] for every factual claim.
                If the answer is not present in the context, reply: "Not found in the uploaded document."

                Context:
                {context}

                Question: {query}
                """
                try:
                    response = client.models.generate_content(
                        model=Q&A error: 404 NOT_FOUND. {'error': {'code': 404, 'message': 'This model models/gemini-2.5-flash is no longer available to new users. Please update your code to use models/gemini-3.5-flash-lite for the latest features and improvements. We recommend you to use the Interactions API (https://aistudio.google.com/docs/get-started).', 'status': 'NOT_FOUND'}},
                        contents=rag_prompt,
                    )
                    st.markdown("### Answer")
                    st.write(response.text)

                    with st.expander("🔎 View Retrieved Source Chunks"):
                        for c in top_chunks:
                            st.markdown(f"**Page {c['page']}** *(similarity: {c['score']:.3f})*")
                            st.caption(c["text"])
                except Exception as e:
                    st.error(f"Q&A error: {e}")
