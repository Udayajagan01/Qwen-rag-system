"""
Configuration — All settings in one place.
Uses Qwen1.5-0.5B-Chat (sentencepiece only, no tiktoken).
NO heavy imports. Just paths and strings.
"""
from pathlib import Path

BASE_DIR    = Path(__file__).resolve().parent
DATA_DIR    = BASE_DIR / "data"
INDEX_DIR   = DATA_DIR / "index"
UPLOAD_DIR  = DATA_DIR / "uploads"
SAMPLE_DIR  = BASE_DIR / "sample_docs"
MODEL_DIR   = BASE_DIR / "models"

for d in [DATA_DIR, INDEX_DIR, UPLOAD_DIR, SAMPLE_DIR, MODEL_DIR]:
    d.mkdir(parents=True, exist_ok=True)

QWEN_MODEL_ID  = "Qwen/Qwen1.5-0.5B-Chat"
QWEN_LOCAL_DIR = MODEL_DIR / "qwen1.5-0.5b-chat"

EMBED_MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"
EMBED_LOCAL_DIR = MODEL_DIR / "embedder"
EMBED_DIM      = 384

CHUNK_SIZE    = 500
CHUNK_OVERLAP = 50
TOP_K         = 5
MIN_SCORE     = 0.20
