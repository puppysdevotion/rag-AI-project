"""离线构建知识库切分与检索索引自检脚本"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.pipeline import DomainRAGPipeline


def main() -> None:
    pipeline = DomainRAGPipeline()
    n_chunks = pipeline.build_knowledge_base(rebuild_chunks=True)
    print(f"[OK] 知识库构建完成，共生成 {n_chunks} 个文档片段。")
    print(f"     切分文件已保存至: {pipeline.config['paths']['processed_chunks_path']}")

    # 快速检查本地模型连通性与可用模型名
    try:
        model_id = pipeline.llm_client.resolve_model()
        print(f"[OK] 本地 LLM API 连通正常，已自动选用模型: {model_id}")
    except Exception as exc:
        print(f"[WARN] 本地 LLM API 暂未连通（不影响离线建库）: {exc}")


if __name__ == "__main__":
    main()
