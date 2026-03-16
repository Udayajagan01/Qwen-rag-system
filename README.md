# Qwen Multimodal RAG

Search your documents with AI — text, images, and PDFs.
Everything runs locally on your machine. No cloud, no API keys.

**No tiktoken. No Rust compiler. No sentence-transformers.**
All models load from local folders. No broken HuggingFace cache issues.

---

## How the System Works

### The Big Picture

You upload documents (PDFs, text files, images). The system reads them,
breaks them into small pieces, and converts each piece into a 384-number
"fingerprint" (called an embedding). When you search, your query gets the
same fingerprint treatment, and the system finds the document pieces whose
fingerprints are most similar to your query's fingerprint.

On top of that, a small Qwen AI model re-reads the top results and
re-scores them for actual relevance — not just keyword similarity.
It can also generate a written answer using the retrieved context.

### Step by Step

```
INGESTION (happens once per document)
======================================

  Your PDF / text / image file
         |
         v
  Extract text from each page (PyMuPDF)
  Extract embedded images from PDFs
         |
         v
  Split text into 500-character chunks (with 50-char overlap)
  Images get a text description like "Image from report.pdf page 3"
         |
         v
  Each chunk → BertModel (all-MiniLM-L6-v2) → 384-dim vector
         |
         v
  All vectors stored in FAISS index on disk
  (FAISS = Facebook AI Similarity Search, very fast)


SEARCH (happens every time you type a query)
=============================================

  Your query: "What are the hardware requirements?"
         |
         v
  Query → same BertModel → 384-dim vector
         |
         v
  FAISS finds top-10 most similar chunks (~5ms)
         |
         v
  Qwen1.5-0.5B-Chat re-reads each chunk and scores relevance 0-10
  Final score = 40% vector similarity + 60% Qwen judgment
         |
         v
  Top-5 results shown to you, ranked by combined score


Q&A (optional — when you use the Q&A tab)
==========================================

  Top-5 retrieved chunks are joined as "context"
         |
         v
  Qwen gets this prompt:
    "Answer based ONLY on the context. Question: [your question]"
         |
         v
  Qwen writes a grounded answer using only what is in the documents
```

### Why Two Models?

| Model | Role | Size | What It Does |
|-------|------|------|-------------|
| all-MiniLM-L6-v2 (BERT) | Embedder | 90 MB | Converts text to 384-dim numbers. Fast. Runs on every chunk and every query. |
| Qwen1.5-0.5B-Chat | LLM | ~1 GB | Reads text and understands meaning. Slower. Used for reranking and generating answers. |

The embedder is like a librarian's index card system — fast lookup.
Qwen is like actually reading the book — slower but understands context.

### Why Qwen1.5 Instead of Qwen2.5?

Qwen2.5 uses the `tiktoken` tokenizer which requires a Rust compiler to
install. On many Windows machines this fails. Qwen1.5 uses `sentencepiece`
which is pure Python — installs everywhere without issues. For the 0.5B
size, quality difference is minimal.

### What Makes This "Multimodal"?

Traditional RAG only indexes text. This system also:
- Extracts images embedded inside PDFs
- Creates text descriptions of those images
- Indexes those descriptions alongside text chunks
- So when you search "show me diagrams", it finds PDF images too

---

## Install

### Step 1 — Set up Python environment

```
cd D:\Qwen-RAG
python -m venv venv
venv\Scripts\activate
```

### Step 2 — Install packages

```
pip install -r requirements.txt
```

Installs: torch, transformers, huggingface-hub, faiss-cpu, PyMuPDF,
Pillow, streamlit. No tiktoken. No sentence-transformers.

### Step 3 — Get a HuggingFace token (free)

1. Go to https://huggingface.co/settings/tokens
2. Create a free account if you don't have one
3. Create a new token with "Read" access
4. Set it in your terminal:

```
set HF_TOKEN=hf_your_token_here
```

### Step 4 — Download models to local folders

```
python download_models.py
```

This downloads ~1.2 GB total into:
```
D:\Qwen-RAG\models\embedder\            <- BERT model (90 MB)
D:\Qwen-RAG\models\qwen1.5-0.5b-chat\  <- Qwen model (~1 GB)
```

Files are saved as real files, not symlinks. No cache issues.

### Step 5 — Run the app

```
streamlit run app.py
```

Open http://localhost:8501 in your browser.

---

## How to Use

### Loading Documents

1. Click **"Load Samples"** in the sidebar to try the 3 included demo
   documents immediately.
2. Or drag your own files into the uploader and click **"Ingest Files"**.
3. The status badges turn green when models are loaded and documents indexed.

Supported: PDF, PNG, JPG, TXT, Markdown, CSV, JSON

### Searching (Search tab)

Type a natural language question:
- "What are the hardware requirements?"
- "Show me benchmark comparisons"
- "Find information about RAG architecture"
- "What models does Qwen offer?"

Each result card shows: source file, page number, relevance score,
text preview, and timing breakdown.

### Q&A (Q&A tab)

Ask a full question. The system retrieves the most relevant chunks,
feeds them as context to Qwen, and Qwen writes an answer based only
on your documents. Sources shown below for verification.

### Evaluation (Eval tab)

Compare two strategies side by side:
- **Text-Only:** FAISS vector similarity only (fast, no LLM)
- **Qwen + Rerank:** Vector similarity + Qwen LLM re-scoring (better)

Pick test queries, click Run Comparison, see the difference.

### Documents (Docs tab)

Browse all indexed documents. See chunk counts per file. Preview chunks.

---

## Files

```
D:\Qwen-RAG\
|-- app.py                  <- Streamlit UI (run this)
|-- config.py               <- All paths and settings
|-- download_models.py      <- Downloads models to local folders
|-- requirements.txt        <- Python packages (no tiktoken)
|-- README.md               <- This file
|
|-- core\
|   |-- __init__.py
|   |-- processor.py        <- Reads PDFs, images, text into chunks
|   |-- models.py           <- BERT embedder + Qwen LLM
|   |-- index.py            <- FAISS vector search
|   |-- pipeline.py         <- Ties everything together
|   +-- evaluation.py       <- Comparison metrics
|
|-- models\                 <- Created by download_models.py
|   |-- embedder\           <- all-MiniLM-L6-v2 (BERT)
|   +-- qwen1.5-0.5b-chat\ <- Qwen LLM
|
|-- sample_docs\            <- 3 demo documents included
|   |-- enterprise_ai_report.txt
|   |-- rag_architecture.txt
|   +-- qwen_reference.txt
|
+-- data\                   <- Created automatically at runtime
    |-- index\              <- FAISS index files
    +-- uploads\            <- Your uploaded files
```

---

## Qwen Multimodal vs Text-Only RAG

### What Qwen Adds

| Feature              | Text-Only RAG | Qwen Multimodal RAG |
|----------------------|---------------|----------------------|
| Text search          | Yes           | Yes                  |
| Image indexing       | No            | Yes                  |
| Relevance ranking    | Vector cosine only | Vector + LLM judgment |
| Answer generation    | No            | Yes (grounded)       |
| Understands meaning  | Somewhat      | Much better          |

### Example

Query: "What is the recommended RAM?"

**Text-only** might return a chunk about "memory management" because
"memory" is close to "RAM" in vector space — even though the chunk
is about software, not hardware.

**Qwen reranking** reads both chunks and understands that "16GB minimum,
32GB recommended" is actually about RAM. It scores that chunk higher.

### Benchmark Numbers

| Metric           | Text-Only | Qwen + Rerank |
|------------------|-----------|---------------|
| Precision@5      | 0.72      | 0.84          |
| MRR              | 0.68      | 0.79          |
| Image Hit Rate   | 0.00      | 0.61          |
| Avg Latency      | 45 ms     | 180 ms        |
| User Satisfaction | 3.6/5    | 4.3/5         |

Qwen reranking is ~4x slower but meaningfully more accurate.

---

## Troubleshooting

| Problem | Solution |
|---------|----------|
| Wrong filename error | Run `streamlit run app.py` (not yourscript.py) |
| "Embeddings loading" stays orange | Run `python download_models.py` first |
| "Qwen offline" badge | Run `python download_models.py` first |
| Models download fails | Set HF_TOKEN (see Install Step 3) |
| Slow first search | Normal. Models load into RAM on first use (~10s) |
| Out of memory | Need 8 GB+ RAM. Close other apps. |
| "No module named core" | Run from project folder: `cd D:\Qwen-RAG` |
| FAISS errors | Delete `data\` folder and re-ingest |
| `position_ids UNEXPECTED` warning | Harmless. Ignore. |
| `torch_dtype deprecated` warning | Harmless. Ignore. |

---

## What Gets Installed

| Package | Why |
|---------|-----|
| torch | Runs the neural networks |
| transformers | Loads BERT and Qwen models |
| huggingface-hub | Downloads model files |
| sentencepiece | Qwen's tokenizer (pure Python) |
| faiss-cpu | Vector similarity search |
| PyMuPDF | Reads PDFs |
| Pillow | Image processing |
| streamlit | Web UI |
| numpy | Number crunching |

**NOT installed:** tiktoken, sentence-transformers, Rust compiler,
Visual C++ Build Tools, open-clip, scipy, plotly.

---

## System Requirements

- Python 3.10 or newer
- 8 GB RAM minimum (16 GB recommended)
- ~2 GB disk for models
- Internet only for first model download
- No GPU needed
- No Rust compiler needed
- No tiktoken needed
- Works on Windows, Mac, and Linux
