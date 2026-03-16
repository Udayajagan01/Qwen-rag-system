"""
Vector Index — FAISS wrapper with JSON metadata.
FAISS imported lazily inside __init__.
"""
import json
import logging
from pathlib import Path
from typing import List, Tuple

import config as cfg

logger = logging.getLogger(__name__)


class VectorIndex:
    def __init__(self):
        import faiss
        import numpy as np
        self._faiss = faiss
        self._np = np
        self.index = faiss.IndexFlatIP(cfg.EMBED_DIM)
        self.metas: List[dict] = []

    def add(self, vectors, metas: List[dict]):
        if vectors.shape[0] != len(metas) or vectors.shape[1] != cfg.EMBED_DIM:
            logger.error("Shape mismatch: vectors %s vs %d metas, expected dim %d",
                         vectors.shape, len(metas), cfg.EMBED_DIM)
            return
        self.index.add(vectors.astype(self._np.float32))
        self.metas.extend(metas)

    def search(self, vec, k: int = cfg.TOP_K) -> List[Tuple[float, dict]]:
        if self.index.ntotal == 0:
            return []
        k = min(k, self.index.ntotal)
        scores, ids = self.index.search(
            vec.reshape(1, -1).astype(self._np.float32), k
        )
        results = []
        for s, i in zip(scores[0], ids[0]):
            # BUG FIX: guard against index out of sync with metadata
            if i < 0 or i >= len(self.metas):
                continue
            if s >= cfg.MIN_SCORE:
                results.append((float(s), self.metas[i]))
        return results

    @property
    def total(self) -> int:
        return self.index.ntotal

    def save(self):
        cfg.INDEX_DIR.mkdir(parents=True, exist_ok=True)
        try:
            self._faiss.write_index(self.index, str(cfg.INDEX_DIR / "vectors.faiss"))
            with open(cfg.INDEX_DIR / "metas.json", "w") as f:
                json.dump(self.metas, f)
        except Exception as e:
            logger.error("Failed to save index: %s", e)

    def load(self) -> bool:
        vf = cfg.INDEX_DIR / "vectors.faiss"
        mf = cfg.INDEX_DIR / "metas.json"
        if not vf.exists() or not mf.exists():
            return False
        try:
            self.index = self._faiss.read_index(str(vf))
            with open(mf) as f:
                self.metas = json.load(f)
            # BUG FIX: validate consistency
            if self.index.ntotal != len(self.metas):
                logger.warning("Index/metadata mismatch (%d vs %d). Resetting.",
                               self.index.ntotal, len(self.metas))
                self.clear()
                return False
            return True
        except Exception as e:
            logger.error("Failed to load index: %s", e)
            return False

    def clear(self):
        self.index = self._faiss.IndexFlatIP(cfg.EMBED_DIM)
        self.metas = []
        for f in cfg.INDEX_DIR.glob("*"):
            try:
                f.unlink(missing_ok=True)
            except Exception:
                pass
