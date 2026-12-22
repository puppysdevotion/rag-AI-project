"""消融实验一键脚本（满足课程设计“至少完成一项对比或消融实验”要求）
包含两项内置消融：
  1. 拒答阈值消融（threshold ∈ [0.0, 0.15, 0.22, 0.30, 0.40]）：权衡误拒率 vs 漏拒率与检索门控拦截率
  2. 文档切分粒度消融（chunk_size ∈ [200, 400, 600]）：对比片段数、Recall@K、MRR 与检索耗时
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.run_eval import compute_retrieval_metrics, load_eval_set, validate_eval_corpus
from src.config_loader import resolve_path
from src.ingestion import ingest_directory
from src.pipeline import DomainRAGPipeline


def run_threshold_ablation(
    pipeline: DomainRAGPipeline,
    eval_items: List[Dict[str, Any]],
    mode: str = "hybrid_rerank",
    thresholds: List[float] | None = None,
) -> str:
    thresholds = thresholds or [0.0, 0.15, 0.22, 0.30, 0.40]
    # 预先完成检索，复用分数以秒级扫完所有阈值
    cached = []
    for item in eval_items:
        ret = pipeline.retrievers[mode].search(item["question"], top_k=pipeline.top_k)
        top_score = max((r.norm_score for r in ret), default=0.0)
        cached.append((bool(item["answerable"]), top_score))

    lines = [
        f"## 消融实验一：第一层检索拒答阈值消融（模式：`{mode}`）\n",
        "> 注：`阈值 = 0.00` 表示关闭第一层检索门控（所有查询均进入 LLM 生成阶段）。\n",
        "| 拒答阈值 τ | 门控拦截率 | 拒答准确率（门控层） | 误拒率 ↓ | 漏拒率 ↓ |",
        "| :---: | :---: | :---: | :---: | :---: |",
    ]
    n_total = len(cached)
    n_ans = sum(1 for a, _ in cached if a)
    n_unans = n_total - n_ans

    for tau in thresholds:
        intercepted = 0
        correct = 0
        false_ref = 0
        missed_ref = 0
        for answerable, score in cached:
            refused = (tau > 0.0) and (score < tau)
            if refused:
                intercepted += 1
            if answerable:
                if refused:
                    false_ref += 1
                else:
                    correct += 1
            else:
                if refused:
                    correct += 1
                else:
                    missed_ref += 1
        lines.append(
            f"| `{tau:.2f}` | {intercepted / max(1, n_total):.2%} | "
            f"{correct / max(1, n_total):.2%} | {false_ref / max(1, n_ans):.2%} | "
            f"{missed_ref / max(1, n_unans):.2%} |"
        )
    return "\n".join(lines)


def run_chunk_size_ablation(
    pipeline: DomainRAGPipeline,
    eval_items: List[Dict[str, Any]],
    mode: str = "hybrid_rerank",
    chunk_sizes: List[int] | None = None,
) -> str:
    chunk_sizes = chunk_sizes or [200, 400, 600]
    raw_dir = resolve_path(pipeline.config["paths"]["raw_data_dir"])
    tmp_chunks = resolve_path(pipeline.config["paths"]["processed_chunks_path"]).with_name("_ablation_chunks.jsonl")
    strategy = pipeline.config["ingestion"].get("strategy", "section")
    overlap = int(pipeline.config["ingestion"].get("chunk_overlap", 60))

    answerable_items = [x for x in eval_items if x["answerable"]]
    lines = [
        f"## 消融实验二：文档切分粒度（chunk_size）消融（模式：`{mode}`）\n",
        f"| chunk_size | 切分片段数 | Recall@{pipeline.top_k} | MRR | 平均检索耗时 (ms) |",
        "| :---: | :---: | :---: | :---: | :---: |",
    ]

    for size in chunk_sizes:
        chunks = ingest_directory(
            raw_dir=raw_dir,
            output_path=tmp_chunks,
            chunk_size=size,
            chunk_overlap=min(overlap, size // 3),
            strategy=strategy,
        )
        pipeline.bm25.build(chunks)
        pipeline.dense.build(chunks)

        recalls, mrrs, lats = [], [], []
        for item in answerable_items:
            t0 = time.perf_counter()
            ret = pipeline.retrievers[mode].search(item["question"], top_k=pipeline.top_k)
            lats.append((time.perf_counter() - t0) * 1000.0)
            m = compute_retrieval_metrics(
                [r.chunk.doc_id for r in ret], item.get("gold_doc_ids", [])
            )
            recalls.append(m["recall"])
            mrrs.append(m["mrr"])

        lines.append(
            f"| `{size}` | {len(chunks)} | {sum(recalls)/max(1, len(recalls)):.2%} | "
            f"{sum(mrrs)/max(1, len(mrrs)):.4f} | {sum(lats)/max(1, len(lats)):.2f} |"
        )

    if tmp_chunks.exists():
        tmp_chunks.unlink()
    # 恢复默认配置索引
    pipeline.build_knowledge_base(rebuild_chunks=True)
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="运行拒答阈值与切分粒度消融实验")
    parser.add_argument("--mode", default="hybrid_rerank", choices=["bm25", "dense", "hybrid_rerank"])
    args = parser.parse_args()

    pipeline = DomainRAGPipeline()
    eval_path = resolve_path(pipeline.config["paths"]["eval_data_path"])
    eval_items = load_eval_set(eval_path)
    with TemporaryDirectory(prefix="rag_policy_ablation_") as scratch:
        pipeline.config["paths"]["processed_chunks_path"] = str(Path(scratch) / "chunks.jsonl")
        pipeline.build_knowledge_base(rebuild_chunks=True)
        validate_eval_corpus(eval_items, pipeline.chunks)
        part1 = run_threshold_ablation(pipeline, eval_items, mode=args.mode)
        part2 = run_chunk_size_ablation(pipeline, eval_items, mode=args.mode)

    report = "# 消融实验结果汇总\n\n" + part1 + "\n\n" + part2 + "\n"
    out_dir = resolve_path(pipeline.config["paths"]["results_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "ablation_summary.md"
    out_path.write_text(report, encoding="utf-8")

    print(report)
    print(f"[OK] 消融实验报告已保存至: {out_path}")


if __name__ == "__main__":
    main()
