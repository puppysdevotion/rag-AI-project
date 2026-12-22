"""核心数据结构定义（组长锁死的模块间契约，组员迭代时请保持字段兼容）"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class DocumentChunk:
    """切分后的知识库文档片段（成员2输出，成员3消费）"""

    chunk_id: str
    doc_id: str
    doc_name: str
    section: str
    page: int
    text: str
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def evidence_location(self) -> str:
        location = ["网页正文" if self.metadata.get("locator") == "html" else f"第 {self.page} 页"]
        if article := self.metadata.get("article"):
            location.append(str(article))
        table_id = self.metadata.get("table_id")
        table_row = self.metadata.get("table_row")
        if table_id is not None and table_row is not None:
            location.append(f"表 {table_id} 第 {table_row} 条数据行")
        return " · ".join(location)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "DocumentChunk":
        return cls(
            chunk_id=data["chunk_id"],
            doc_id=data["doc_id"],
            doc_name=data["doc_name"],
            section=data.get("section", ""),
            page=int(data.get("page", 1)),
            text=data["text"],
            metadata=data.get("metadata", {}),
        )


@dataclass
class RetrievedChunk:
    """检索/重排返回结果（成员3输出，成员4消费）"""

    chunk: DocumentChunk
    score: float            # 原始分数
    norm_score: float       # 归一化相关性分数 [0, 1]，用于第一层拒答门控
    source: str             # "bm25" | "dense" | "hybrid_rerank"
    rank: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "chunk_id": self.chunk.chunk_id,
            "doc_id": self.chunk.doc_id,
            "doc_name": self.chunk.doc_name,
            "section": self.chunk.section,
            "page": self.chunk.page,
            "text": self.chunk.text,
            "score": round(self.score, 4),
            "norm_score": round(self.norm_score, 4),
            "source": self.source,
            "rank": self.rank,
        }


@dataclass
class CitationItem:
    """可追溯的原始证据引用条目"""

    index: int              # 对应回答中的 [1], [2], ...
    chunk_id: str
    doc_name: str
    section: str
    page: int
    snippet: str
    norm_score: float
    source_url: str = ""
    location: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class QAResponse:
    """端到端问答系统统一输出（成员4输出，成员5/6消费）"""

    question: str
    retrieval_mode: str
    answer: str
    refused: bool
    refusal_reason: str = ""             # "" | "retrieval_below_threshold" | "llm_insufficient_evidence" | "missing_valid_citation"
    missing_info: str = ""               # 提示用户补充的信息
    citations: List[CitationItem] = field(default_factory=list)
    retrieved_chunks: List[RetrievedChunk] = field(default_factory=list)
    latency_ms: Dict[str, float] = field(default_factory=dict)
    raw_llm_output: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "question": self.question,
            "retrieval_mode": self.retrieval_mode,
            "answer": self.answer,
            "refused": self.refused,
            "refusal_reason": self.refusal_reason,
            "missing_info": self.missing_info,
            "citations": [c.to_dict() for c in self.citations],
            "retrieved_chunks": [r.to_dict() for r in self.retrieved_chunks],
            "latency_ms": {k: round(v, 2) for k, v in self.latency_ms.items()},
        }
