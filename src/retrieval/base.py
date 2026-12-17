"""检索与重排模块抽象基类（成员3迭代优化时请严格遵守接口签名）"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import List

from src.schemas import DocumentChunk, RetrievedChunk


class BaseRetriever(ABC):
    """检索器统一接口"""

    name: str = "base"

    @abstractmethod
    def build(self, chunks: List[DocumentChunk]) -> None:
        """根据文档片段构建索引"""

    @abstractmethod
    def search(self, query: str, top_k: int = 5) -> List[RetrievedChunk]:
        """输入用户问题，返回按相关性降序排列的 RetrievedChunk 列表"""


class BaseReranker(ABC):
    """重排器统一接口"""

    name: str = "base_reranker"

    @abstractmethod
    def rerank(
        self, query: str, candidates: List[RetrievedChunk], top_k: int = 5
    ) -> List[RetrievedChunk]:
        """对初筛候选片段进行精排，并输出归一化分数 norm_score ∈ [0, 1]"""
