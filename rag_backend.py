
import os
import numpy as np
import faiss
import google.generativeai as genai

from dotenv import load_dotenv
from pypdf import PdfReader

# -----------------------------
# 1. Gemini Configuration
# -----------------------------
import streamlit as st

load_dotenv()

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY") or st.secrets.get("GOOGLE_API_KEY")
if not GOOGLE_API_KEY:
    raise ValueError("GOOGLE_API_KEY not found. Check your .env file.")

genai.configure(api_key=GOOGLE_API_KEY)

GEN_MODEL_NAME = "gemini-3.5-flash-lite"
EMBED_MODEL_NAME = "models/gemini-embedding-001"

gen_model = genai.GenerativeModel(GEN_MODEL_NAME)


# -----------------------------
# 2. PDF Loader
# -----------------------------

def load_pdf(file_path):

    reader = PdfReader(file_path)
    pages_data = []

    for page_num, page in enumerate(reader.pages, start=1):

        text = (page.extract_text() or "").strip()

        if text:
            pages_data.append({
                "source": os.path.basename(file_path),
                "page": page_num,
                "text": text
            })

    return pages_data


# -----------------------------
# 3. Text Chunking
# -----------------------------

def chunk_pages(pages_data, chunk_size=150, overlap=30):

    chunks = []
    chunk_id = 0

    for page in pages_data:

        words = page["text"].split()
        start = 0

        while start < len(words):

            end = start + chunk_size

            chunks.append({
                "id": chunk_id,
                "text": " ".join(words[start:end]),
                "source": page["source"],
                "page": page["page"]
            })

            chunk_id += 1

            if end >= len(words):
                break

            start = end - overlap

    return chunks


# -----------------------------
# 4. Gemini Embeddings
# -----------------------------

def embed_texts(texts, task_type="retrieval_document"):

    embeddings = []

    for text in texts:

        result = genai.embed_content(
            model=EMBED_MODEL_NAME,
            content=text,
            task_type=task_type
        )

        embeddings.append(result["embedding"])

    return np.array(embeddings, dtype="float32")


# -----------------------------
# 5. FAISS Vector Database
# -----------------------------

def build_vector_index(chunks):

    if not chunks:
        raise ValueError("No readable text found in the uploaded PDFs.")

    texts = [chunk["text"] for chunk in chunks]

    embeddings = embed_texts(
        texts,
        task_type="retrieval_document"
    )

    faiss.normalize_L2(embeddings)

    dimension = embeddings.shape[1]

    index = faiss.IndexFlatIP(dimension)
    index.add(embeddings)

    return index


# -----------------------------
# 6. Similarity Search
# -----------------------------

def retrieve_relevant_chunks(
    question, index, chunks, top_k=4
):

    query_embedding = embed_texts(
        [question],
        task_type="retrieval_query"
    )

    faiss.normalize_L2(query_embedding)

    k = min(top_k, index.ntotal)

    scores, indices = index.search(query_embedding, k)

    results = []

    for score, idx in zip(scores[0], indices[0]):

        if idx == -1:
            continue

        chunk = chunks[idx].copy()
        chunk["score"] = float(score)

        results.append(chunk)

    return results


# -----------------------------
# 7. Prompt Builder
# -----------------------------

def build_prompt(question, retrieved_chunks, chat_history=None):

    context = ""

    for chunk in retrieved_chunks:

        context += (
            f"\nSource: {chunk['source']}, "
            f"Page: {chunk['page']}\n"
            f"{chunk['text']}\n"
        )

    history_text = ""

    if chat_history:

        for turn in chat_history[-6:]:

            history_text += (
                f"{turn['role']}: {turn['content']}\n"
            )

    prompt = f"""
You are CampusGPT, an AI learning assistant.

Answer using only the uploaded document context.

If the answer is unavailable, say:
"I couldn't find that information in the uploaded PDF(s)."

Always cite the source and page number.

Previous conversation:
{history_text}

Document context:
{context}

Question:
{question}
"""

    return prompt


# -----------------------------
# 8. Answer Generation
# -----------------------------

def generate_answer(prompt):

    response = gen_model.generate_content(prompt)

    return response.text or "Unable to generate an answer."


# -----------------------------
# 9. Complete RAG Pipeline
# -----------------------------

def process_documents(file_paths):

    all_pages = []

    for path in file_paths:
        all_pages.extend(load_pdf(path))

    if not all_pages:
        raise ValueError(
            "No readable text found. The PDFs may be scanned."
        )

    chunks = chunk_pages(
        all_pages,
        chunk_size=150,
        overlap=30
    )

    index = build_vector_index(chunks)

    return index, chunks


def ask(question, index, chunks, chat_history=None, top_k=4):

    retrieved = retrieve_relevant_chunks(
        question,
        index,
        chunks,
        top_k
    )

    if not retrieved:

        answer = "I couldn't find that information in the uploaded PDF(s)."

    else:

        prompt = build_prompt(
            question,
            retrieved,
            chat_history
        )

        answer = generate_answer(prompt)

    return answer, retrieved
