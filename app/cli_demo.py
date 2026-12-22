"""命令行交互演示工具（零前端依赖，用于组长快速验证全流程）"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.pipeline import DomainRAGPipeline


def print_response(resp) -> None:
    print("\n" + "=" * 68)
    status = f"🛑 可信拒答 ({resp.refusal_reason})" if resp.refused else "✅ 有据回答"
    print(
        f"状态: {status} | 检索模式: {resp.retrieval_mode} | "
        f"耗时: {resp.latency_ms.get('total_ms', 0):.1f} ms "
        f"(检索 {resp.latency_ms.get('retrieval_ms', 0):.1f} ms / 生成 {resp.latency_ms.get('generation_ms', 0):.1f} ms)"
    )
    print("-" * 68)
    print(resp.answer)
    if resp.refused and resp.missing_info:
        print(f"\n💡 补充建议: {resp.missing_info}")
    if resp.citations:
        print("\n📎 原始证据引用:")
        for c in resp.citations:
            snippet = c.snippet.replace("\n", " ")
            if len(snippet) > 120:
                snippet = snippet[:120] + "..."
            print(
                f"  [{c.index}] {c.doc_name} | {c.section} ({c.location or f'第 {c.page} 页'}, 相关性={c.norm_score:.2f})"
            )
            if c.source_url:
                print(f"      来源: {c.source_url}")
            print(f"      原文: {snippet}")
    print("=" * 68 + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="领域知识库问答系统 CLI 演示")
    parser.add_argument(
        "--mode",
        choices=["bm25", "dense", "hybrid_rerank"],
        help="检索模式，省略时使用配置中的默认方案",
    )
    parser.add_argument("--question", type=str, default="", help="单次提问（留空则进入交互模式）")
    args = parser.parse_args()

    pipeline = DomainRAGPipeline()
    n = pipeline.build_knowledge_base(rebuild_chunks=True)
    print(f"知识库已就绪（{n} 个片段），当前检索模式: {args.mode}")
    print(f"本地 LLM 接口: {pipeline.config['generation']['base_url']}")

    if args.question:
        resp = pipeline.ask(args.question, retrieval_mode=args.mode)
        print_response(resp)
        return

    print("输入问题开始测试（输入 /mode bm25|dense|hybrid_rerank 切换模式，输入 exit 退出）：\n")
    mode = args.mode or pipeline.default_mode
    while True:
        try:
            q = input(f"[{mode}] 请输入问题 > ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not q or q.lower() in {"exit", "quit"}:
            break
        if q.startswith("/mode "):
            new_mode = q.split(maxsplit=1)[1].strip()
            if new_mode in {"bm25", "dense", "hybrid_rerank"}:
                mode = new_mode
                print(f"已切换检索模式为: {mode}")
            else:
                print("可选模式: bm25 | dense | hybrid_rerank")
            continue
        resp = pipeline.ask(q, retrieval_mode=mode)
        print_response(resp)


if __name__ == "__main__":
    main()
