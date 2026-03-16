"""
Document Processor
Reads PDFs, images, text files. Returns chunks of text.
Heavy imports (fitz, PIL) inside functions, not at module level.
"""
import hashlib
import io
from pathlib import Path
from dataclasses import dataclass
from typing import List, Optional

import config as cfg


@dataclass
class Chunk:
    chunk_id: str
    source: str
    page: Optional[int]
    kind: str  # "text" or "image"
    text: str
    image: object = None  # PIL.Image or None


def _hash(path: Path) -> str:
    try:
        return hashlib.md5(f"{path.name}{path.stat().st_size}".encode()).hexdigest()[:10]
    except OSError:
        # File might not exist or be inaccessible
        return hashlib.md5(path.name.encode()).hexdigest()[:10]


def _split(text: str) -> List[str]:
    if not text or not text.strip():
        return []
    step = cfg.CHUNK_SIZE - cfg.CHUNK_OVERLAP
    if step <= 0:
        # Safety: prevent infinite loop if misconfigured
        step = max(cfg.CHUNK_SIZE, 1)
    chunks = []
    start = 0
    while start < len(text):
        piece = text[start : start + cfg.CHUNK_SIZE].strip()
        if piece:
            chunks.append(piece)
        start += step
    return chunks


def process_pdf(path: Path) -> List[Chunk]:
    import fitz
    from PIL import Image

    fid = _hash(path)
    out: List[Chunk] = []
    try:
        doc = fitz.open(str(path))
    except Exception:
        return []
    for pn in range(len(doc)):
        page = doc[pn]
        text = page.get_text("text") or ""
        for i, t in enumerate(_split(text)):
            out.append(Chunk(f"{fid}_p{pn}_t{i}", path.name, pn + 1, "text", t))
        for idx, img_info in enumerate(page.get_images(full=True)):
            try:
                raw = doc.extract_image(img_info[0])
                pil = Image.open(io.BytesIO(raw["image"])).convert("RGB")
                if pil.width < 80 or pil.height < 80:
                    continue
                desc = f"Image from {path.name} page {pn+1} ({pil.width}x{pil.height}px)"
                out.append(Chunk(f"{fid}_p{pn}_i{idx}", path.name, pn + 1, "image", desc, pil))
            except Exception:
                continue
    doc.close()
    return out


def process_image(path: Path) -> List[Chunk]:
    from PIL import Image

    fid = _hash(path)
    try:
        img = Image.open(path).convert("RGB")
    except Exception:
        return []
    desc = f"Standalone image: {path.name} ({img.width}x{img.height}px)"
    return [Chunk(f"{fid}_img", path.name, None, "image", desc, img)]


def process_text(path: Path) -> List[Chunk]:
    fid = _hash(path)
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except Exception:
        return []
    return [Chunk(f"{fid}_t{i}", path.name, None, "text", t) for i, t in enumerate(_split(text))]


HANDLERS = {
    ".pdf": process_pdf,
    ".png": process_image, ".jpg": process_image,
    ".jpeg": process_image, ".gif": process_image,
    ".bmp": process_image, ".webp": process_image,
    ".txt": process_text, ".md": process_text,
    ".csv": process_text, ".json": process_text,
    ".log": process_text, ".html": process_text,
}


def process_file(path: Path) -> List[Chunk]:
    if not path.exists():
        return []
    handler = HANDLERS.get(path.suffix.lower())
    return handler(path) if handler else []


def process_folder(folder: Path) -> List[Chunk]:
    if not folder.exists():
        return []
    out = []
    for f in sorted(folder.rglob("*")):
        if f.is_file() and f.suffix.lower() in HANDLERS:
            out.extend(process_file(f))
    return out
