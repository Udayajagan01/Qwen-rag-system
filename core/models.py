"""
Models — Embedder + Qwen1.5-0.5B-Chat LLM.
sentencepiece only. Zero tiktoken.
Loads from LOCAL folders (not HF cache) to avoid Windows symlink bugs.
Run download_models.py first to populate the local folders.
"""
import re
import logging
from typing import List, Tuple

import config as cfg

logger = logging.getLogger(__name__)


class Embedder:
    """
    Text embeddings using all-MiniLM-L6-v2.
    Loads from local folder using BertTokenizer/BertModel (pure Python).
    """

    def __init__(self):
        self._model = None
        self._tokenizer = None
        self._failed = False

    def _load(self):
        if self._model is not None:
            return
        if self._failed:
            raise RuntimeError("Embedder previously failed to load")
        try:
            from transformers import BertTokenizer, BertModel

            # Use local dir if it has files, else download from HF
            local = str(cfg.EMBED_LOCAL_DIR)
            model_file = cfg.EMBED_LOCAL_DIR / "config.json"
            path = local if model_file.exists() else cfg.EMBED_MODEL_ID

            logger.info("Loading embedder from: %s", path)
            self._tokenizer = BertTokenizer.from_pretrained(path)
            self._model = BertModel.from_pretrained(path).eval()
            logger.info("Embedder loaded OK.")
        except Exception as e:
            self._failed = True
            logger.error("Failed to load embedder: %s", e)
            raise

    def encode(self, texts: List[str]):
        import torch
        import numpy as np

        self._load()

        inputs = self._tokenizer(
            texts, padding=True, truncation=True,
            max_length=256, return_tensors="pt",
        )

        with torch.no_grad():
            outputs = self._model(**inputs)

        # Mean pooling
        token_embs = outputs.last_hidden_state
        mask = inputs["attention_mask"].unsqueeze(-1).float()
        pooled = (token_embs * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)

        # L2 normalize
        normed = pooled / pooled.norm(dim=1, keepdim=True).clamp(min=1e-9)

        return normed.numpy().astype(np.float32)

    @property
    def ready(self) -> bool:
        try:
            self._load()
            return True
        except Exception:
            return False


class QwenLLM:
    """
    Qwen1.5-0.5B-Chat for reranking + Q&A.
    sentencepiece tokenizer. No tiktoken.
    Loads from local folder.
    """

    def __init__(self):
        self._model = None
        self._tokenizer = None
        self._ok = None

    def _load(self):
        if self._model is not None:
            return
        if self._ok is False:
            return
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        # Use local dir if it has files, else download from HF
        model_file = cfg.QWEN_LOCAL_DIR / "config.json"
        path = str(cfg.QWEN_LOCAL_DIR) if model_file.exists() else cfg.QWEN_MODEL_ID

        logger.info("Loading Qwen from: %s", path)
        try:
            self._tokenizer = AutoTokenizer.from_pretrained(
                path, trust_remote_code=True
            )
            self._model = AutoModelForCausalLM.from_pretrained(
                path, torch_dtype=torch.float32, trust_remote_code=True,
            ).eval()
            self._ok = True
        except Exception as e:
            logger.error("Qwen load failed: %s", e)
            self._ok = False

    @property
    def available(self) -> bool:
        if self._ok is None:
            try:
                self._load()
            except Exception:
                self._ok = False
        return bool(self._ok)

    def generate(self, prompt: str, max_tokens: int = 300) -> str:
        import torch
        self._load()
        if not self._ok:
            return "[Model not loaded]"
        try:
            msgs = [{"role": "user", "content": prompt}]
            try:
                text = self._tokenizer.apply_chat_template(
                    msgs, tokenize=False, add_generation_prompt=True,
                )
            except Exception:
                text = f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n"
            ids = self._tokenizer(text, return_tensors="pt")
            with torch.no_grad():
                out = self._model.generate(
                    **ids, max_new_tokens=max_tokens,
                    do_sample=False, pad_token_id=self._tokenizer.eos_token_id,
                )
            new = out[0][ids["input_ids"].shape[1]:]
            return self._tokenizer.decode(new, skip_special_tokens=True).strip()
        except Exception as e:
            logger.error("Generation failed: %s", e)
            return "[Generation error]"

    def rerank(self, query: str, items: List[Tuple[float, dict]], top_n: int = 5):
        if not self.available or not items:
            return items[:top_n]
        scored = []
        for vec_score, meta in items:
            passage = meta.get("text", "")[:500]
            if not passage.strip():
                scored.append((vec_score, meta))
                continue
            prompt = (
                "Rate relevance 0-10. Reply ONLY a number.\n\n"
                f"Query: {query}\nPassage: {passage}\nScore:"
            )
            try:
                resp = self.generate(prompt, max_tokens=5)
                nums = re.findall(r"(\d+(?:\.\d+)?)", resp)
                llm = float(nums[0]) / 10.0 if nums else vec_score
                llm = max(0.0, min(1.0, llm))
            except Exception:
                llm = vec_score
            scored.append((0.4 * vec_score + 0.6 * llm, meta))
        scored.sort(key=lambda x: x[0], reverse=True)
        return scored[:top_n]

    def answer(self, query: str, contexts: List[str]) -> str:
        if not contexts:
            return "No relevant context found to answer this question."
        ctx = "\n---\n".join(c[:600] for c in contexts[:5])
        prompt = (
            "Answer based ONLY on the context. "
            "If the answer is not there, say so.\n\n"
            f"Context:\n{ctx}\n\nQuestion: {query}\nAnswer:"
        )
        return self.generate(prompt, max_tokens=400)

    def save_local(self):
        if self._model and self._tokenizer:
            cfg.QWEN_LOCAL_DIR.mkdir(parents=True, exist_ok=True)
            self._model.save_pretrained(str(cfg.QWEN_LOCAL_DIR))
            self._tokenizer.save_pretrained(str(cfg.QWEN_LOCAL_DIR))
