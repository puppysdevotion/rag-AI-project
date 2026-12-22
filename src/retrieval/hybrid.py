"""方案 C：混合检索（BM25 + Dense + RRF 融合）+ 重排序"""

from __future__ import annotations

import os
from typing import Dict, List

from src.retrieval.base import BaseReranker, BaseRetriever
from src.schemas import DocumentChunk, RetrievedChunk


class HybridRerankRetriever(BaseRetriever):
    name = "hybrid_rerank"

    def __init__(
        self,
        bm25_retriever: BaseRetriever,
        dense_retriever: BaseRetriever,
        reranker: BaseReranker,
        recall_top_n: int = 12,
        rrf_k: int = 60,
    ) -> None:
        self.bm25 = bm25_retriever
        self.dense = dense_retriever
        self.reranker = reranker
        self.recall_top_n = recall_top_n
        self.rrf_k = rrf_k
        self.expand = os.getenv("RAG_EXPAND", "0") == "1"
        self.skip_rerank = False

    def build(self, chunks: List[DocumentChunk]) -> None:
        self.bm25.build(chunks)
        self.dense.build(chunks)

    def search(self, query: str, top_k: int = 5) -> List[RetrievedChunk]:
        if not query.strip() or top_k <= 0:
            return []
        if self.expand:
            from src.retrieval.rewrite import expand_query
            query = expand_query(query)
        bm25_hits = self.bm25.search(query, top_k=self.recall_top_n)
        dense_hits = self.dense.search(query, top_k=self.recall_top_n)

        rrf_scores: Dict[str, float] = {}
        best_norm: Dict[str, float] = {}
        chunk_map: Dict[str, DocumentChunk] = {}

        for hits in (bm25_hits, dense_hits):
            for rank, item in enumerate(hits, start=1):
                cid = item.chunk.chunk_id
                chunk_map[cid] = item.chunk
                rrf_scores[cid] = rrf_scores.get(cid, 0.0) + 1.0 / (self.rrf_k + rank)
                best_norm[cid] = max(best_norm.get(cid, 0.0), item.norm_score)

        if not rrf_scores:
            return []

        fused_ids = sorted(rrf_scores.keys(), key=lambda c: rrf_scores[c], reverse=True)
        candidates = [
            RetrievedChunk(
                chunk=chunk_map[cid],
                score=rrf_scores[cid],
                norm_score=best_norm[cid],
                source=self.name,
                rank=idx,
            )
            for idx, cid in enumerate(fused_ids[: self.recall_top_n], start=1)
        ]

        if self.skip_rerank:
            return candidates[:top_k]
        return self.reranker.rerank(query, candidates, top_k=top_k)
