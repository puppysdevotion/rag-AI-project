"""轻量级 HTTP REST API 服务（默认端口 8000，零额外依赖）
既满足课程设计“API 服务”交付形态，也方便组员前端/脚本通过 HTTP 调用 RAG 系统。

启动方式：
    python app/api_server.py --host 0.0.0.0 --port 8000

接口说明：
    GET  /health   -> 健康检查（返回知识库片段数与当前模型接口）
    POST /api/ask  -> JSON 请求体: {"question": "...", "mode": "hybrid_rerank", "top_k": 4}
                      可选临时覆盖组员自己的 API: "api_base_url", "api_key", "model"
"""

from __future__ import annotations

import argparse
import json
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.generation.llm_client import LocalOpenAIClient
from src.pipeline import DomainRAGPipeline


def make_handler(pipeline: DomainRAGPipeline):
    class RAGAPIHandler(BaseHTTPRequestHandler):
        def _send_json(self, status_code: int, payload: Dict[str, Any]) -> None:
            body = json.dumps(payload, ensure_ascii=False, indent=2).encode("utf-8")
            self.send_response(status_code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")
            self.end_headers()
            self.wfile.write(body)

        def do_OPTIONS(self) -> None:
            self._send_json(200, {"ok": True})

        def do_GET(self) -> None:
            if self.path.rstrip("/") == "/health":
                self._send_json(
                    200,
                    {
                        "status": "ok",
                        "chunks": len(pipeline.chunks),
                        "default_mode": pipeline.default_mode,
                        "llm_base_url": pipeline.llm_client.base_url,
                    },
                )
                return
            self._send_json(
                404,
                {
                    "error": "Not Found",
                    "available_endpoints": ["GET /health", "POST /api/ask"],
                },
            )

        def do_POST(self) -> None:
            if self.path.rstrip("/") != "/api/ask":
                self._send_json(404, {"error": "Not Found"})
                return

            length = int(self.headers.get("Content-Length", 0))
            raw = self.rfile.read(length).decode("utf-8", errors="ignore")
            try:
                body = json.loads(raw) if raw else {}
            except json.JSONDecodeError:
                self._send_json(400, {"error": "Invalid JSON body"})
                return

            question = str(body.get("question", "")).strip()
            if not question:
                self._send_json(400, {"error": "Missing required field: question"})
                return

            mode = str(body.get("mode", pipeline.default_mode))
            top_k = int(body.get("top_k", pipeline.top_k))

            # 允许调用方在请求中临时传入自己的 OpenAI 兼容 API 配置
            custom_base = body.get("api_base_url")
            custom_key = body.get("api_key")
            custom_model = body.get("model")
            original_client = pipeline.generator.llm
            try:
                if custom_base or custom_key or custom_model:
                    pipeline.generator.llm = LocalOpenAIClient(
                        base_url=custom_base or original_client.base_url,
                        api_key=custom_key or original_client.api_key,
                        model=custom_model or original_client._configured_model,
                        timeout_sec=original_client.timeout_sec,
                        bypass_proxy="auto",
                    )
                resp = pipeline.ask(question=question, retrieval_mode=mode, top_k=top_k)
                self._send_json(200, resp.to_dict())
            except Exception as exc:
                self._send_json(500, {"error": str(exc)})
            finally:
                pipeline.generator.llm = original_client

    return RAGAPIHandler


def main() -> None:
    parser = argparse.ArgumentParser(description="启动领域知识库问答 HTTP API 服务")
    parser.add_argument("--host", default="0.0.0.0", help="监听地址（默认 0.0.0.0）")
    parser.add_argument("--port", type=int, default=8000, help="监听端口（默认 8000）")
    args = parser.parse_args()

    pipeline = DomainRAGPipeline()
    n = pipeline.build_knowledge_base(rebuild_chunks=True)
    print(f"[OK] 知识库已加载（{n} 个片段），当前默认 LLM 接口: {pipeline.llm_client.base_url}")
    print(f"[OK] REST API 服务已启动: http://{args.host}:{args.port}")
    print("     健康检查: GET  /health")
    print("     问答接口: POST /api/ask")

    server = ThreadingHTTPServer((args.host, args.port), make_handler(pipeline))
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n服务已停止。")


if __name__ == "__main__":
    main()
