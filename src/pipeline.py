"""端到端 RAG 流水线封装（组长维护的主入口，供评测脚本与 Web 演示界面统一调用）"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Dict, List

from src.config_loader import load_config, resolve_path
from src.generation import GroundedAnswerGenerator, LocalOpenAIClient
from src.generation.answer_generator import MarginGate
from src.ingestion import ingest_directory, load_chunks
from src.retrieval import (
    BM25Retriever,
    CrossEncoderReranker,
    DenseRetriever,
    HeuristicReranker,
    HybridRerankRetriever,
)
from src.schemas import DocumentChunk, QAResponse


class DomainRAGPipeline:
    """统一管理 离线切分/索引 + 三种检索模式切换 + 引用与可信拒答生成"""

    def __init__(self, config_path: str | Path = "configs/config.yaml") -> None:
        self.config: Dict[str, Any] = load_config(config_path)
        self.chunks: List[DocumentChunk] = []

        ret_cfg = self.config["retrieval"]
        self.default_mode: str = ret_cfg.get("default_mode", "hybrid_rerank")
        self.top_k: int = int(ret_cfg.get("top_k", 4))

        # 初始化三种检索器
        bm25_cfg = ret_cfg.get("bm25", {})
        self.bm25 = BM25Retriever(
            k1=float(bm25_cfg.get("k1", 1.5)),
            b=float(bm25_cfg.get("b", 0.75)),
        )

        dense_cfg = ret_cfg.get("dense", {})
        self.dense = DenseRetriever(
            backend=dense_cfg.get("backend", "tfidf_cosine"),
            model_name=dense_cfg.get("model_name", "BAAI/bge-small-zh-v1.5"),
            api_base_url=dense_cfg.get("api_base_url", ""),
            api_key=dense_cfg.get("api_key", "EMPTY"),
        )

        rerank_cfg = ret_cfg.get("reranker", {})
        if rerank_cfg.get("backend") == "cross_encoder":
            reranker = CrossEncoderReranker(
                model_name=rerank_cfg.get("model_name", "BAAI/bge-reranker-v2-m3")
            )
        else:
            reranker = HeuristicReranker()

        self.hybrid_rerank = HybridRerankRetriever(
            bm25_retriever=self.bm25,
            dense_retriever=self.dense,
            reranker=reranker,
            recall_top_n=int(ret_cfg.get("recall_top_n", 12)),
            rrf_k=int(ret_cfg.get("rrf_k", 60)),
        )

        self.retrievers = {
            "bm25": self.bm25,
            "dense": self.dense,
            "hybrid_rerank": self.hybrid_rerank,
        }

        # 初始化本地 LLM 与可信生成器
        gen_cfg = self.config["generation"]
        ref_cfg = self.config["refusal"]
        self.llm_client = LocalOpenAIClient(
            base_url=gen_cfg["base_url"],
            api_key=gen_cfg.get("api_key", "EMPTY"),
            model=gen_cfg.get("model", "auto"),
            timeout_sec=int(gen_cfg.get("timeout_sec", 60)),
            bypass_proxy=gen_cfg.get("bypass_proxy", "auto"),
        )
        self.generator = GroundedAnswerGenerator(
            llm_client=self.llm_client,
            temperature=float(gen_cfg.get("temperature", 0.1)),
            max_tokens=int(gen_cfg.get("max_tokens", 800)),
            enable_retrieval_gate=bool(ref_cfg.get("enable_retrieval_gate", True)),
            score_thresholds=ref_cfg.get("score_thresholds", {}),
            require_valid_citation=bool(ref_cfg.get("require_valid_citation", True)),
            verify_claims=bool(ref_cfg.get("verify_claims", False)),
            margin_gates={
                mode: MarginGate(**settings)
                for mode, settings in ref_cfg.get("margin_gates", {}).items()
            } if ref_cfg.get("enable_margin_gate", False) else None,
        )

    def build_knowledge_base(self, rebuild_chunks: bool = True) -> int:
        """执行离线文档切分并构建全部检索索引"""
        raw_dir = resolve_path(self.config["paths"]["raw_data_dir"])
        chunks_path = resolve_path(self.config["paths"]["processed_chunks_path"])
        ing_cfg = self.config["ingestion"]

        if rebuild_chunks or not chunks_path.exists():
            self.chunks = ingest_directory(
                raw_dir=raw_dir,
                output_path=chunks_path,
                chunk_size=int(ing_cfg.get("chunk_size", 400)),
                chunk_overlap=int(ing_cfg.get("chunk_overlap", 60)),
                strategy=ing_cfg.get("strategy", "section"),
            )
        else:
            self.chunks = load_chunks(chunks_path)

        # 构建 BM25 与 Dense 索引（Hybrid 直接复用两者）
        self.bm25.build(self.chunks)
        self.dense.build(self.chunks)
        return len(self.chunks)

    def ask(
        self,
        question: str,
        retrieval_mode: str | None = None,
        top_k: int | None = None,
    ) -> QAResponse:
        if not self.chunks:
            self.build_knowledge_base(rebuild_chunks=False)

        mode = retrieval_mode or self.default_mode
        if mode not in self.retrievers:
            raise ValueError(
                f"不支持的检索模式 '{mode}'，可选值：{list(self.retrievers.keys())}"
            )
        k = top_k or self.top_k

        t0 = time.perf_counter()
        retrieved = self.retrievers[mode].search(question, top_k=k)
        t1 = time.perf_counter()
        response = self.generator.generate(
            question=question,
            retrieval_mode=mode,
            retrieved=retrieved,
        )
        t2 = time.perf_counter()

        response.latency_ms = {
            "retrieval_ms": (t1 - t0) * 1000.0,
            "generation_ms": (t2 - t1) * 1000.0,
            "total_ms": (t2 - t0) * 1000.0,
        }
        return response
