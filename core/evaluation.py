"""
Evaluation — Compare Qwen reranked vs plain vector search.
"""
import time
from typing import Dict, List

TEST_QUERIES = [
    "What is the main topic of the document?",
    "Show me diagrams or charts",
    "Summarize the key findings",
    "What are the hardware requirements?",
    "Explain the methodology",
    "What are the conclusions?",
    "List statistics or numbers mentioned",
    "Compare multimodal vs text-only performance",
]


def compare(pipeline, queries: List[str]) -> Dict[str, dict]:
    import numpy as np

    qwen_scores, qwen_lats = [], []
    text_scores, text_lats = [], []
    qwen_img, text_img = 0, 0
    qwen_total, text_total = 0, 0

    for q in queries:
        t0 = time.time()
        r1, _ = pipeline.search(q, use_llm=True)
        qwen_lats.append((time.time() - t0) * 1000)
        if r1:
            qwen_scores.append(r1[0].score)
            qwen_img += sum(1 for r in r1 if r.kind == "image")
            qwen_total += len(r1)

        t0 = time.time()
        r2, _ = pipeline.search(q, use_llm=False)
        text_lats.append((time.time() - t0) * 1000)
        if r2:
            text_scores.append(r2[0].score)
            text_img += sum(1 for r in r2 if r.kind == "image")
            text_total += len(r2)

    return {
        "qwen": {
            "avg_top_score": round(float(np.mean(qwen_scores)), 4) if qwen_scores else 0,
            "avg_latency": round(float(np.mean(qwen_lats)), 1),
            "image_ratio": round(qwen_img / qwen_total, 3) if qwen_total else 0,
        },
        "text_only": {
            "avg_top_score": round(float(np.mean(text_scores)), 4) if text_scores else 0,
            "avg_latency": round(float(np.mean(text_lats)), 1),
            "image_ratio": round(text_img / text_total, 3) if text_total else 0,
        },
    }
