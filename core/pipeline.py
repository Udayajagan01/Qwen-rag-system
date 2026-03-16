"""
Pipeline — ingest, embed, index, search, rerank, answer.
Single class the Streamlit app uses.
All heavy imports happen inside methods, not at module level.
"""
import logging
import time
from pathlib import Path
from typing import List, Tuple, Optional
from dataclasses import dataclass

import config as cfg

logger = logging.getLogger(__name__)


@dataclass
class Result:
    score: float
    text: str
    source: str
    page: Optional[int]
    kind: str
    image: object = None  # PIL.Image or None


class Pipeline:
    def __init__(self):
        from core.models import Embedder, QwenLLM
        from core.index import VectorIndex

        self.embedder = Embedder()
        self.index = VectorIndex()
        self.llm = QwenLLM()
        self._images = {}
        self._known_files = set()

        # Load persisted index and rebuild stats from metadata
        if self.index.load():
            self._rebuild_stats()

    def _rebuild_stats(self):
        """BUG FIX: Reconstruct stats from loaded metadata so they survive restarts."""
        self._known_files = set()
        for m in self.index.metas:
            self._known_files.add(m.get("source", ""))

    @property
    def n_docs(self) -> int:
        return len(self._known_files)

    @property
    def n_text(self) -> int:
        return sum(1 for m in self.index.metas if m.get("kind") == "text")

    @property
    def n_img(self) -> int:
        return sum(1 for m in self.index.metas if m.get("kind") == "image")

    def ingest_file(self, path: Path) -> int:
        from core.processor import process_file
        try:
            chunks = process_file(path)
            if not chunks:
                return 0
            self._add_chunks(chunks)
            self.index.save()
            return len(chunks)
        except Exception as e:
            logger.error("Failed to ingest %s: %s", path, e)
            return 0

    def ingest_folder(self, folder: Path) -> int:
        from core.processor import process_folder
        try:
            chunks = process_folder(folder)
            if not chunks:
                return 0
            self._add_chunks(chunks)
            self.index.save()
            return len(chunks)
        except Exception as e:
            logger.error("Failed to ingest folder %s: %s", folder, e)
            return 0

    def _add_chunks(self, chunks):
        texts = [c.text for c in chunks]
        vecs = self.embedder.encode(texts)
        metas = []
        for c in chunks:
            metas.append({
                "chunk_id": c.chunk_id, "source": c.source,
                "page": c.page, "kind": c.kind, "text": c.text,
            })
            if c.image:
                self._images[c.chunk_id] = c.image
            self._known_files.add(c.source)
        self.index.add(vecs, metas)

    def search(self, query: str, use_llm: bool = True) -> Tuple[List[Result], dict]:
        timing = {}
        try:
            t0 = time.time()
            qvec = self.embedder.encode([query])[0]
            timing["embed"] = round((time.time() - t0) * 1000)
        except Exception as e:
            logger.error("Embed failed: %s", e)
            return [], {"error": "embed failed"}

        t0 = time.time()
        hits = self.index.search(qvec, k=cfg.TOP_K * 2 if use_llm else cfg.TOP_K)
        timing["faiss"] = round((time.time() - t0) * 1000)

        if use_llm and self.llm.available and hits:
            t0 = time.time()
            hits = self.llm.rerank(query, hits, top_n=cfg.TOP_K)
            timing["rerank"] = round((time.time() - t0) * 1000)
        else:
            hits = hits[: cfg.TOP_K]

        timing["total"] = sum(timing.values())
        results = []
        for score, meta in hits:
            results.append(Result(
                score=score, text=meta.get("text", ""),
                source=meta.get("source", ""), page=meta.get("page"),
                kind=meta.get("kind", "text"),
                image=self._images.get(meta.get("chunk_id")),
            ))
        return results, timing

    def ask(self, query: str) -> Tuple[str, List[Result], dict]:
        results, timing = self.search(query, use_llm=True)
        contexts = [r.text for r in results if r.text]
        t0 = time.time()
        try:
            answer = self.llm.answer(query, contexts)
        except Exception as e:
            logger.error("Answer generation failed: %s", e)
            answer = "Sorry, answer generation failed. See the retrieved documents below."
        timing["answer"] = round((time.time() - t0) * 1000)
        return answer, results, timing

    def clear(self):
        self.index.clear()
        self._images.clear()
        self._known_files.clear()

    @property
    def total_vectors(self) -> int:
        return self.index.total
