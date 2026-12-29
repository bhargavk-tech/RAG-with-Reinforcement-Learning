
# RAG with Reinforcement Learning

An experimental Retrieval-Augmented Generation (RAG) project exploring semantic document retrieval, vector similarity search, and reinforcement learning-based retrieval optimization.

The project is being developed in multiple versions, starting with a baseline RAG pipeline and progressing towards reinforcement learning-based improvements.

## Project Overview

Retrieval-Augmented Generation (RAG) combines information retrieval with Large Language Models (LLMs).

Instead of relying entirely on the knowledge stored within an LLM, the system retrieves relevant information from external documents and uses it as context to generate answers.

This project implements a document retrieval pipeline using Sentence Transformers and FAISS, with Google Gemini for answer generation.

## Architecture

```text
             PDF Document
                  |
                  v
           Text Extraction
                  |
                  v
          Section Detection
                  |
                  v
          Sentence Chunking
             + Overlap
                  |
                  v
       Sentence Transformers
          (Embeddings)
                  |
                  v
             FAISS Index
                  |
                  v
          Similarity Search
                  |
                  v
          Top-K Retrieval
                  |
                  v
          Context Construction
                  |
                  v
          Google Gemini API
                  |
                  v
             Final Answer
```

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Core implementation |
| PyMuPDF | PDF text extraction |
| Sentence Transformers | Semantic embeddings |
| all-MiniLM-L6-v2 | Embedding model |
| FAISS | Vector indexing and similarity search |
| NumPy | Numerical operations |
| Google Gemini | LLM-based answer generation |

## Project Structure

```text
RAG-with-Reinforcement-Learning/
│
├── rag-v1/
│   ├── rag_pipeline.py
│   ├── requirements.txt
│   └── README.md
│
├── rl-v1/
│
├── rl-v2/
│
├── .gitignore
└── README.md
```

## RAG V1 – Baseline Implementation

The first version implements a basic semantic document retrieval pipeline.

### Key Components

**1. PDF Extraction**

Extracts text from PDF documents using PyMuPDF.

**2. Section Detection**

Identifies numbered sections and associates document content with their respective headings.

**3. Text Chunking**

Splits extracted text into smaller sentence-based chunks with configurable overlap.

**4. Embedding Generation**

Uses the `all-MiniLM-L6-v2` Sentence Transformer model to convert text chunks into dense vector representations.

**5. Vector Indexing**

Uses FAISS with `IndexFlatIP` to perform exact inner-product similarity search on normalized embeddings.

**6. Semantic Retrieval**

Converts user queries into embeddings and retrieves the most relevant document chunks using similarity scores.

**7. Answer Generation**

Passes the retrieved context and user query to Google Gemini to generate a context-based response.

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/bhargavk-tech/RAG-with-Reinforcement-Learning.git

cd RAG-with-Reinforcement-Learning
```

### 2. Navigate to RAG V1

```bash
cd rag-v1
```

### 3. Create a Virtual Environment

```bash
python -m venv .venv
```

Activate it:

Windows:

```powershell
.venv\Scripts\activate
```

Linux / macOS:

```bash
source .venv/bin/activate
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

### 5. Configure Gemini API Key

Obtain a Google Gemini API key and configure it as an environment variable.

Windows PowerShell:

```powershell
$env:GEMINI_API_KEY="YOUR_API_KEY"
```

Linux / macOS:

```bash
export GEMINI_API_KEY="YOUR_API_KEY"
```

### 6. Run the Pipeline

```bash
python rag_pipeline.py "path/to/your/document.pdf"
```

You can also customize retrieval parameters:

```bash
python rag_pipeline.py "path/to/your/document.pdf" --question "Your question here" --top-k 3 --chunk-size 5 --overlap 1
```

## Current Status

| Component | Status |
|---|---|
| Baseline RAG Pipeline (V1) | Implemented |
| Reinforcement Learning V1 | Experimental |
| Reinforcement Learning V2 | Experimental |

Further implementation details and documentation for the reinforcement learning versions will be added as development progresses.

## Future Improvements

- Experiment with different chunking strategies.
- Evaluate retrieval performance across different top-k values.
- Improve document section detection.
- Explore reinforcement learning for retrieval optimization.
- Evaluate retrieval quality and answer relevance.
- Experiment with different embedding models.

## Author

**Bhargav K**

Computer Science and Engineering (Data Science)  
SJB Institute of Technology, Bengaluru

- GitHub: [bhargavk-tech](https://github.com/bhargavk-tech)
- LinkedIn: [Bhargav K](https://www.linkedin.com/in/bhargav-k-519498398/)

---

*This project is an ongoing exploration of Retrieval-Augmented Generation, semantic search, and reinforcement learning.*
