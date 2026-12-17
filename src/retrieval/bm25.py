"""方案 A（基线）：BM25 关键词检索（成员3可进一步接入自定义领域词典与停用词表）"""

from __future__ import annotations

import math
from collections import Counter
from typing import Dict, List

from src.retrieval.base import BaseRetriever
from src.retrieval.tokenizer import tokenize
from src.schemas import DocumentChunk, RetrievedChunk


class BM25Retriever(BaseRetriever):
    name = "bm25"

    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.chunks: List[DocumentChunk] = []
        self.doc_freqs: List[Counter[str]] = []
        self.doc_lens: List[int] = []
        self.avg_dl: float = 0.0
        self.idf: Dict[str, float] = {}

    def build(self, chunks: List[DocumentChunk]) -> None:
        self.chunks = list(chunks)
        self.doc_freqs = []
        self.doc_lens = []
        df_counter: Counter[str] = Counter()

        for chunk in self.chunks:
            tokens = tokenize(chunk.text)
            tf = Counter(tokens)
            self.doc_freqs.append(tf)
            self.doc_lens.append(len(tokens))
            for term in tf.keys():
                df_counter[term] += 1

        n_docs = len(self.chunks)
        self.avg_dl = (sum(self.doc_lens) / n_docs) if n_docs > 0 else 0.0
        self.idf = {
            term: math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
            for term, df in df_counter.items()
        }

    def _score_doc(self, q_tokens: List[str], doc_idx: int) -> float:
        tf_map = self.doc_freqs[doc_idx]
        dl = self.doc_lens[doc_idx]
        if dl == 0 or self.avg_dl == 0:
            return 0.0
        score = 0.0
        for term in q_tokens:
            if term not in tf_map:
                continue
            tf = tf_map[term]
            idf = self.idf.get(term, 0.0)
            denom = tf + self.k1 * (1.0 - self.b + self.b * dl / self.avg_dl)
            score += idf * (tf * (self.k1 + 1.0)) / denom
        return score

    def search(self, query: str, top_k: int = 5) -> List[RetrievedChunk]:
        if not self.chunks:
            return []
        q_tokens = tokenize(query)
        if not q_tokens:
            return []

        # 计算理论最大匹配分用于将 BM25 分数稳定映射到 [0, 1]，便于拒答门控
        max_possible = sum(
            self.idf.get(t, 0.0) * (self.k1 + 1.0) for t in set(q_tokens)
        )
        max_possible = max(max_possible, 1e-6)

        scored = []
        for idx in range(len(self.chunks)):
            raw_score = self._score_doc(q_tokens, idx)
            if raw_score > 0:
                norm_score = min(1.0, raw_score / max_possible)
                scored.append((raw_score, norm_score, idx))

        scored.sort(key=lambda x: x[0], reverse=True)
        results: List[RetrievedChunk] = []
        for rank, (raw_score, norm_score, idx) in enumerate(scored[:top_k], start=1):
            results.append(
                RetrievedChunk(
                    chunk=self.chunks[idx],
                    score=raw_score,
                    norm_score=norm_score,
                    source=self.name,
                    rank=rank,
                )
            )
        return results
