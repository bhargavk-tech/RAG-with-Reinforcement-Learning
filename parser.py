
import argparse
import re
from pathlib import Path

import faiss
import numpy as np
import pymupdf
from sentence_transformers import SentenceTransformer
from google import genai


# ---------------- CONFIGURATION ----------------

EMBEDDING_MODEL = "all-MiniLM-L6-v2"
LLM_MODEL = "gemini-3.1-flash-lite"

CHUNK_SIZE = 5
CHUNK_OVERLAP = 1
TOP_K = 2


# ---------------- PDF EXTRACTION ----------------

def extract_pdf_text(pdf_path):
    """Extract text from all pages of a PDF."""

    pdf_path = Path(pdf_path)

    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    full_text = ""

    with pymupdf.open(pdf_path) as doc:
        for page in doc:
            full_text += page.get_text("text") + "\n"

    if not full_text.strip():
        raise ValueError("No text could be extracted from the PDF.")

    return full_text


# ---------------- SECTION DETECTION ----------------

def extract_sections(full_text):
    """Identify numbered sections and their corresponding content."""

    lines = full_text.split("\n")

    sections = []
    current_section = "Document"
    current_content = []

    i = 0

    while i < len(lines):
        line = lines[i].strip()

        # Handle headings such as: 1 Introduction
        match = re.match(r"^(\d+(?:\.\d+)*)\s+(.+)$", line)

        if match:
            if current_content:
                sections.append(
                    (current_section, current_content)
                )

            current_section = f"{match.group(1)} {match.group(2)}"
            current_content = []

        # Handle headings where the number and title
        # appear on separate lines.
        elif re.fullmatch(r"\d+(?:\.\d+)*", line):
            next_index = i + 1

            while next_index < len(lines) and not lines[next_index].strip():
                next_index += 1

            if next_index < len(lines):
                title = lines[next_index].strip()

                if len(title) <= 100 and not re.search(r"[.!?]$", title):
                    if current_content:
                        sections.append(
                            (current_section, current_content)
                        )

                    current_section = f"{line} {title}"
                    current_content = []
                    i = next_index

        else:
            current_content.append(line)

        i += 1

    # Save the final section
    if current_content:
        sections.append((current_section, current_content))

    return sections


# ---------------- TEXT CHUNKING ----------------

def chunk_text(text, chunk_size, overlap):
    """Split text into sentence-based chunks with overlap."""

    if chunk_size <= 0:
        raise ValueError("Chunk size must be greater than zero.")

    if overlap < 0 or overlap >= chunk_size:
        raise ValueError(
            "Overlap must be non-negative and smaller than chunk size."
        )

    sentences = re.split(r"(?<=[.!?])\s+", text.strip())

    sentences = [
        sentence.strip()
        for sentence in sentences
        if sentence.strip()
    ]

    chunks = []
    step = chunk_size - overlap

    for start in range(0, len(sentences), step):
        chunk = " ".join(sentences[start:start + chunk_size])

        if chunk:
            chunks.append(chunk)

    return chunks


def create_chunks(sections, chunk_size, overlap):
    """Create chunks while preserving their section information."""

    final_chunks = []

    for section_title, content in sections:

        section_text = " ".join(content)

        chunks = chunk_text(
            section_text,
            chunk_size,
            overlap
        )

        for chunk in chunks:
            final_chunks.append(
                f"{section_title}\n{chunk}"
            )

    if not final_chunks:
        raise ValueError("No chunks were generated.")

    return final_chunks


# ---------------- EMBEDDING GENERATION ----------------

def generate_embeddings(chunks, model):
    """Generate normalized-compatible float32 embeddings."""

    embeddings = model.encode(
        chunks,
        convert_to_numpy=True,
        show_progress_bar=True
    )

    embeddings = np.ascontiguousarray(
        embeddings.astype("float32")
    )

    return embeddings


# ---------------- FAISS INDEXING ----------------

def create_faiss_index(embeddings):
    """Create a FAISS index using inner product similarity."""

    faiss.normalize_L2(embeddings)

    index = faiss.IndexFlatIP(
        embeddings.shape[1]
    )

    index.add(embeddings)

    return index


# ---------------- RETRIEVAL ----------------

def retrieve_chunks(question, model, index, final_chunks, top_k):
    """Retrieve the most semantically similar chunks."""

    if top_k <= 0:
        raise ValueError("top_k must be greater than zero.")

    query = model.encode(
        [question],
        convert_to_numpy=True
    )

    query = np.ascontiguousarray(
        query.astype("float32")
    )

    faiss.normalize_L2(query)

    k = min(top_k, index.ntotal)

    scores, indices = index.search(query, k)

    retrieved_chunks = []

    for score, idx in zip(scores[0], indices[0]):

        if idx == -1:
            continue

        retrieved_chunks.append(
            (final_chunks[idx], float(score))
        )

    return retrieved_chunks


# ---------------- LLM GENERATION ----------------

def generate_answer(question, retrieved_chunks, client, model_name):
    """Generate an answer using retrieved context."""

    context = "\n\n".join(
        chunk for chunk, score in retrieved_chunks
    )

    prompt = f"""
Answer the question using only the context provided below.

If the context does not contain sufficient information,
state that clearly instead of inventing an answer.

Context:
{context}

Question:
{question}

Answer:
"""

    response = client.models.generate_content(
        model=model_name,
        contents=prompt
    )

    return response.text


# ---------------- MAIN PIPELINE ----------------

def main():

    parser = argparse.ArgumentParser(
        description="Semantic PDF Retrieval using RAG"
    )

    parser.add_argument("pdf_path", help="Path to the input PDF")
    parser.add_argument(
        "--question",
        default="Why does the decoder use masking in self-attention?"
    )

    parser.add_argument("--chunk-size", type=int, default=CHUNK_SIZE)
    parser.add_argument("--overlap", type=int, default=CHUNK_OVERLAP)
    parser.add_argument("--top-k", type=int, default=TOP_K)

    args = parser.parse_args()

    print("\n[1] Extracting PDF text...")

    full_text = extract_pdf_text(args.pdf_path)

    print("\n[2] Detecting document sections...")

    sections = extract_sections(full_text)

    print(f"Sections detected: {len(sections)}")

    print("\n[3] Creating chunks...")

    final_chunks = create_chunks(
        sections,
        args.chunk_size,
        args.overlap
    )

    print(f"Total chunks generated: {len(final_chunks)}")

    print("\n[4] Loading embedding model...")

    embedding_model = SentenceTransformer(
        EMBEDDING_MODEL
    )

    print("\n[5] Generating embeddings...")

    embeddings = generate_embeddings(
        final_chunks,
        embedding_model
    )

    print(f"Embedding shape: {embeddings.shape}")

    print("\n[6] Creating FAISS index...")

    index = create_faiss_index(embeddings)

    print(f"FAISS index size: {index.ntotal}")

    print("\n[7] Retrieving relevant chunks...")

    retrieved_chunks = retrieve_chunks(
        args.question,
        embedding_model,
        index,
        final_chunks,
        args.top_k
    )

    for i, (chunk, score) in enumerate(retrieved_chunks, 1):
        print(f"\nRetrieved Chunk {i} | Similarity: {score:.4f}")
        print(chunk)

    print("\n[8] Generating answer using Gemini...")

    client = genai.Client()

    answer = generate_answer(
        args.question,
        retrieved_chunks,
        client,
        LLM_MODEL
    )

    print("\n========== FINAL ANSWER ==========\n")
    print(answer)


if __name__ == "__main__":
    main()
