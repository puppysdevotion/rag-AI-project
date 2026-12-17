"""本地 OpenAI 兼容 LLM 客户端（零额外依赖，默认绕过系统代理直连 Tailscale 主机）"""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from typing import Dict, List, Optional


class LocalOpenAIClient:
    """支持 Chat Completions (/v1/chat/completions) 与自动模型发现 (/v1/models)"""

    def __init__(
        self,
        base_url: str,
        api_key: str = "EMPTY",
        model: str = "auto",
        timeout_sec: int = 60,
        bypass_proxy: bool = True,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self._configured_model = model
        self._resolved_model: Optional[str] = None if model == "auto" else model
        self.timeout_sec = timeout_sec
        self.bypass_proxy = bypass_proxy
        # bypass_proxy=True 时忽略 Windows/环境变量中的 HTTP 代理，防止 Tailscale IP 报 502 Bad Gateway
        self._opener = (
            urllib.request.build_opener(urllib.request.ProxyHandler({}))
            if bypass_proxy
            else urllib.request.build_opener()
        )

    def _headers(self) -> Dict[str, str]:
        return {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
        }

    def list_models(self) -> List[str]:
        url = f"{self.base_url}/models"
        req = urllib.request.Request(url, headers=self._headers(), method="GET")
        with self._opener.open(req, timeout=min(10, self.timeout_sec)) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return [item["id"] for item in data.get("data", []) if "id" in item]

    def resolve_model(self) -> str:
        if self._resolved_model:
            return self._resolved_model
        try:
            models = self.list_models()
        except urllib.error.HTTPError as e:
            body = e.read().decode("utf-8", errors="ignore")
            raise RuntimeError(
                f"请求 {self.base_url}/models 失败 HTTP {e.code}: {body or e.reason}"
            ) from e
        except urllib.error.URLError as e:
            raise RuntimeError(
                f"无法直连 {self.base_url}/models: {e}"
            ) from e

        if not models:
            raise RuntimeError(
                f"无法从 {self.base_url}/models 获取可用模型列表，请在 configs/config.yaml 中手动指定 generation.model。"
            )
        self._resolved_model = models[0]
        return self._resolved_model

    def chat(
        self,
        messages: List[Dict[str, str]],
        temperature: float = 0.1,
        max_tokens: int = 800,
    ) -> str:
        model_id = self.resolve_model()
        url = f"{self.base_url}/chat/completions"
        payload = {
            "model": model_id,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        req = urllib.request.Request(
            url,
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers=self._headers(),
            method="POST",
        )
        try:
            with self._opener.open(req, timeout=self.timeout_sec) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            body = e.read().decode("utf-8", errors="ignore")
            raise RuntimeError(
                f"LLM API 请求失败 HTTP {e.code} ({url}): {body or e.reason}"
            ) from e
        except urllib.error.URLError as e:
            raise RuntimeError(
                f"无法连接本地模型服务 {url}，请确认 Tailscale 在线且端口可达: {e}"
            ) from e

        choices = data.get("choices", [])
        if not choices:
            raise RuntimeError(f"LLM API 返回空 choices: {data}")
        return (choices[0].get("message", {}).get("content") or "").strip()
