import os
import io
from typing import List, Dict, Tuple

import numpy as np
import streamlit as st
from google import genai
from pypdf import PdfReader
from docx import Document
from dotenv import load_dotenv

load_dotenv()
# -----------------------------
# Basic App Configuration
# -----------------------------
st.set_page_config(
    page_title="RAG Based Document Chatbot",
    page_icon="🤖",
    layout="wide",
)


# -----------------------------
# Helper Functions
# -----------------------------
def get_api_key() -> str:
    """Read Gemini API key from Streamlit secrets or environment variables."""
    try:
        if "GEMINI_API_KEY" in st.secrets:
            return st.secrets["GEMINI_API_KEY"]
    except Exception:
        pass

    return os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY", "")


def create_client() -> genai.Client:
    api_key = get_api_key()
    if not api_key:
        st.error(
            "Gemini API key missing. Add GEMINI_API_KEY in Streamlit secrets or local environment."
        )
        st.stop()
    return genai.Client(api_key=api_key)


def read_pdf(uploaded_file) -> List[Dict]:
    """Extract text page-wise from a PDF file."""
    pdf_reader = PdfReader(io.BytesIO(uploaded_file.getvalue()))
    pages = []
    for page_no, page in enumerate(pdf_reader.pages, start=1):
        text = page.extract_text() or ""
        if text.strip():
            pages.append(
                {
                    "source": uploaded_file.name,
                    "page": page_no,
                    "text": text.strip(),
                }
            )
    return pages


def read_docx(uploaded_file) -> List[Dict]:
    """Extract text from a DOCX file."""
    doc = Document(io.BytesIO(uploaded_file.getvalue()))
    paragraphs = [p.text for p in doc.paragraphs if p.text.strip()]
    text = "\n".join(paragraphs)
    return [{"source": uploaded_file.name, "page": "N/A", "text": text.strip()}] if text.strip() else []


def read_txt(uploaded_file) -> List[Dict]:
    """Extract text from a TXT file."""
    raw = uploaded_file.getvalue()
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        text = raw.decode("latin-1", errors="ignore")
    return [{"source": uploaded_file.name, "page": "N/A", "text": text.strip()}] if text.strip() else []


def extract_documents(uploaded_files) -> List[Dict]:
    """Extract text from all uploaded documents."""
    extracted = []
    for uploaded_file in uploaded_files:
        filename = uploaded_file.name.lower()
        if filename.endswith(".pdf"):
            extracted.extend(read_pdf(uploaded_file))
        elif filename.endswith(".docx"):
            extracted.extend(read_docx(uploaded_file))
        elif filename.endswith(".txt"):
            extracted.extend(read_txt(uploaded_file))
    return extracted


def split_text(text: str, chunk_size: int = 900, overlap: int = 150) -> List[str]:
    """Split large text into overlapping chunks for retrieval."""
    words = text.split()
    if not words:
        return []

    chunks = []
    start = 0
    while start < len(words):
        end = start + chunk_size
        chunk = " ".join(words[start:end])
        chunks.append(chunk)
        start = end - overlap
        if start < 0:
            start = 0
        if start >= len(words):
            break
    return chunks


def make_chunks(extracted_docs: List[Dict]) -> List[Dict]:
    """Create retrievable chunks with metadata."""
    all_chunks = []
    for doc in extracted_docs:
        chunks = split_text(doc["text"])
        for index, chunk in enumerate(chunks, start=1):
            all_chunks.append(
                {
                    "source": doc["source"],
                    "page": doc["page"],
                    "chunk_no": index,
                    "text": chunk,
                }
            )
    return all_chunks


def get_embedding(client: genai.Client, text: str) -> List[float]:
    """Create embedding for a single text chunk using Gemini embedding model."""
    result = client.models.embed_content(
        model="gemini-embedding-001",
        contents=text,
    )
    embedding = result.embeddings[0]
    return list(embedding.values)


def create_embeddings(client: genai.Client, chunks: List[Dict]) -> np.ndarray:
    """Create embeddings for document chunks."""
    vectors = []
    progress = st.progress(0, text="Creating embeddings...")
    total = len(chunks)

    for i, chunk in enumerate(chunks, start=1):
        vectors.append(get_embedding(client, chunk["text"]))
        progress.progress(i / total, text=f"Creating embeddings... {i}/{total}")

    progress.empty()
    return np.array(vectors, dtype=np.float32)


def cosine_similarity(query_vector: np.ndarray, document_vectors: np.ndarray) -> np.ndarray:
    """Calculate cosine similarity between query and document embeddings."""
    query_norm = np.linalg.norm(query_vector)
    doc_norms = np.linalg.norm(document_vectors, axis=1)
    denominator = doc_norms * query_norm
    denominator[denominator == 0] = 1e-10
    return np.dot(document_vectors, query_vector) / denominator


def retrieve_relevant_chunks(
    client: genai.Client,
    question: str,
    chunks: List[Dict],
    embeddings: np.ndarray,
    top_k: int = 4,
) -> List[Dict]:
    """Retrieve the most relevant chunks for a user question."""
    query_embedding = np.array(get_embedding(client, question), dtype=np.float32)
    scores = cosine_similarity(query_embedding, embeddings)
    top_indices = scores.argsort()[-top_k:][::-1]

    results = []
    for idx in top_indices:
        item = chunks[int(idx)].copy()
        item["score"] = float(scores[int(idx)])
        results.append(item)
    return results


def generate_answer(client: genai.Client, question: str, retrieved_chunks: List[Dict]) -> str:
    """Generate answer using retrieved document context with safe error handling."""

    if not retrieved_chunks:
        return "The answer is not available in the uploaded document."

    best_score = max(chunk.get("score", 0) for chunk in retrieved_chunks)

    if best_score < 0.30:
        return "The answer is not available in the uploaded document."

    context_parts = []
    for i, chunk in enumerate(retrieved_chunks, start=1):
        context_parts.append(
            f"Source {i}: {chunk['source']} | Page: {chunk['page']} | Chunk: {chunk['chunk_no']}\n{chunk['text']}"
        )

    context = "\n\n".join(context_parts)

    prompt = f"""
You are a helpful RAG based document assistant.
Answer the user's question using only the provided document context.
If the answer is not present in the context, clearly say that the answer is not available in the uploaded document.
Do not use outside knowledge.
Keep the answer simple and clear.

DOCUMENT CONTEXT:
{context}

USER QUESTION:
{question}

ANSWER:
"""

    try:
        response = client.models.generate_content(
            model="gemini-2.5-flash-lite",
            contents=prompt,
        )
        return response.text or "No answer generated."

    except Exception as e:
        error_text = str(e)

        if "503" in error_text or "UNAVAILABLE" in error_text or "ServerError" in error_text:
            return "Gemini API is temporarily unavailable or busy. Please try again after 1-2 minutes."

        if "429" in error_text or "quota" in error_text.lower():
            return "Gemini API quota limit has been reached. Please try again later or use another API key."

        return "An error occurred while generating the answer. Please try again."

# -----------------------------
# UI
# -----------------------------
st.title("🤖 RAG Based Document Chatbot")
st.write(
    "Upload PDF, DOCX, or TXT files and ask questions. The chatbot retrieves relevant document parts and generates answers from them."
)

with st.sidebar:
    st.header("Project Info")
    st.write("**Type:** RAG Based Chatbot")
    st.write("**Frontend:** Streamlit")
    st.write("**LLM:** Gemini")
    st.write("**Retrieval:** Embeddings + Cosine Similarity")
    st.divider()
    top_k = st.slider("Relevant chunks to retrieve", min_value=2, max_value=8, value=4)

client = create_client()

uploaded_files = st.file_uploader(
    "Upload your documents",
    type=["pdf", "docx", "txt"],
    accept_multiple_files=True,
)

if "chunks" not in st.session_state:
    st.session_state.chunks = []
if "embeddings" not in st.session_state:
    st.session_state.embeddings = None
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

if uploaded_files:
    if st.button("Process Documents"):
        with st.spinner("Reading documents..."):
            extracted_docs = extract_documents(uploaded_files)

        if not extracted_docs:
            st.error("No readable text found. Try another document.")
            st.stop()

        chunks = make_chunks(extracted_docs)
        if not chunks:
            st.error("Could not create document chunks.")
            st.stop()

        embeddings = create_embeddings(client, chunks)
        st.session_state.chunks = chunks
        st.session_state.embeddings = embeddings
        st.session_state.chat_history = []
        st.success(f"Documents processed successfully. Total chunks created: {len(chunks)}")

if st.session_state.chunks and st.session_state.embeddings is not None:
    st.subheader("Ask a Question")

    for message in st.session_state.chat_history:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    question = st.chat_input("Ask anything from the uploaded document...")

    if question:
        st.session_state.chat_history.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):
            with st.spinner("Searching document and generating answer..."):
                retrieved = retrieve_relevant_chunks(
                    client=client,
                    question=question,
                    chunks=st.session_state.chunks,
                    embeddings=st.session_state.embeddings,
                    top_k=top_k,
                )
                answer = generate_answer(client, question, retrieved)

            st.markdown(answer)

            with st.expander("View retrieved document chunks"):
                for item in retrieved:
                    st.write(
                        f"**Source:** {item['source']} | **Page:** {item['page']} | **Chunk:** {item['chunk_no']} | **Score:** {item['score']:.4f}"
                    )
                    st.write(item["text"][:1200])
                    st.divider()

        st.session_state.chat_history.append({"role": "assistant", "content": answer})
else:
    st.info("Upload documents and click 'Process Documents' to start chatting.")
