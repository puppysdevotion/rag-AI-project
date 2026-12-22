"""重排器模块（支持零依赖启发式重排 MVP + 本地 Cross-Encoder 精排）"""

from __future__ import annotations

import math
import os
from typing import List

from src.retrieval.base import BaseReranker
from src.retrieval.tokenizer import tokenize
from src.schemas import RetrievedChunk


class HeuristicReranker(BaseReranker):
    """零依赖轻量级重排器：结合词汇覆盖率、关键词命中密度与初筛分数"""

    name = "heuristic_reranker"

    def __init__(self, evidence=None):
        self.evidence = os.getenv("RAG_EVIDENCE", "0") == "1" if evidence is None else evidence

    def rerank(
        self, query: str, candidates: List[RetrievedChunk], top_k: int = 5
    ) -> List[RetrievedChunk]:
        if not candidates:
            return []
        q_tokens = list(dict.fromkeys(tokenize(query)))
        q_set = set(q_tokens)

        rescored: List[RetrievedChunk] = []
        for cand in candidates:
            d_tokens = set(tokenize(cand.chunk.text))
            overlap = len(q_set & d_tokens) / max(1, len(q_set))
            # 检查标题命中加权
            title_tokens = set(tokenize(cand.chunk.section + " " + cand.chunk.doc_name))
            title_overlap = len(q_set & title_tokens) / max(1, len(q_set))
            # 融合初筛归一化分 + 词汇覆盖 + 标题相关性
            combined = 0.45 * cand.norm_score + 0.40 * overlap + 0.15 * title_overlap
            if self.evidence:
                from src.retrieval.rewrite import evidence_score
                combined = evidence_score(query, cand.chunk.text, combined)
            combined = max(0.0, min(1.0, combined))
            rescored.append(
                RetrievedChunk(
                    chunk=cand.chunk,
                    score=combined,
                    norm_score=combined,
                    source="hybrid_rerank",
                )
            )

        rescored.sort(key=lambda x: x.norm_score, reverse=True)
        for rank, item in enumerate(rescored[:top_k], start=1):
            item.rank = rank
        return rescored[:top_k]


class CrossEncoderReranker(BaseReranker):
    """成员3进阶方案：使用 BAAI/bge-reranker-v2-m3 等交叉编码器精排"""

    name = "cross_encoder_reranker"

    def __init__(self, model_name: str = "BAAI/bge-reranker-v2-m3") -> None:
        self.model_name = model_name
        self._model = None

    def _get_model(self):
        if self._model is None:
            from sentence_transformers import CrossEncoder

            self._model = CrossEncoder(self.model_name)
        return self._model

    @staticmethod
    def _sigmoid(x: float) -> float:
        return 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, x))))

    def rerank(
        self, query: str, candidates: List[RetrievedChunk], top_k: int = 5
    ) -> List[RetrievedChunk]:
        if not candidates:
            return []
        model = self._get_model()
        pairs = [(query, c.chunk.text) for c in candidates]
        # Request logits explicitly so the calibration transform is applied once.
        from torch.nn import Identity
        raw_scores = model.predict(pairs, activation_fn=Identity(), batch_size=8)

        rescored: List[RetrievedChunk] = []
        for cand, raw in zip(candidates, raw_scores):
            raw_f = float(raw)
            norm = self._sigmoid(raw_f)
            rescored.append(
                RetrievedChunk(
                    chunk=cand.chunk,
                    score=raw_f,
                    norm_score=norm,
                    source="hybrid_rerank",
                )
            )
        rescored.sort(key=lambda x: x.score, reverse=True)
        for rank, item in enumerate(rescored[:top_k], start=1):
            item.rank = rank
        return rescored[:top_k]
