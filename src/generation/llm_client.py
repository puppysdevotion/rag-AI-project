"""本地/云端 OpenAI 兼容 LLM 客户端（智能判断 Tailscale/内网直连绕过代理，公网 API 正常走系统代理）"""

from __future__ import annotations

import ipaddress
import json
import urllib.error
import urllib.parse
import urllib.request
from typing import Dict, List, Optional, Union


def _is_private_or_tailscale(url: str) -> bool:
    host = (urllib.parse.urlparse(url).hostname or "").lower()
    if host in {"localhost", "127.0.0.1", "::1"}:
        return True
    try:
        ip = ipaddress.ip_address(host)
        # 私有内网 + Tailscale CGNAT 网段 (100.64.0.0/10)
        tailscale_net = ipaddress.ip_network("100.64.0.0/10")
        return ip.is_private or ip.is_loopback or (ip in tailscale_net)
    except ValueError:
        return False


class LocalOpenAIClient:
    """支持任意 OpenAI 兼容 Chat Completions 接口（Tailscale / Ollama / DeepSeek / 通义千问 / 硅基流动）"""

    def __init__(
        self,
        base_url: str,
        api_key: str = "EMPTY",
        model: str = "auto",
        timeout_sec: int = 60,
        bypass_proxy: Union[bool, str] = "auto",
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self._configured_model = model
        self._resolved_model: Optional[str] = None if model == "auto" else model
        self.timeout_sec = timeout_sec

        if isinstance(bypass_proxy, str) and bypass_proxy.lower() == "auto":
            should_bypass = _is_private_or_tailscale(self.base_url)
        else:
            should_bypass = bool(bypass_proxy)

        self.bypass_proxy = should_bypass
        self._opener = (
            urllib.request.build_opener(urllib.request.ProxyHandler({}))
            if should_bypass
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
                f"请求 {self.base_url}/models 失败 HTTP {e.code}: {body or e.reason}。"
                "如果使用云端 API，请在 configs/config.local.yaml 中明确指定 generation.model。"
            ) from e
        except urllib.error.URLError as e:
            raise RuntimeError(
                f"无法连接 {self.base_url}/models: {e}"
            ) from e

        if not models:
            raise RuntimeError(
                f"无法从 {self.base_url}/models 获取可用模型列表，请在 configs/config.local.yaml 中手动指定 generation.model。"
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
                f"无法连接模型服务 {url}，请检查网络、API Base URL 或 configs/config.local.yaml 配置: {e}"
            ) from e

        choices = data.get("choices", [])
        if not choices:
            raise RuntimeError(f"LLM API 返回空 choices: {data}")
        return (choices[0].get("message", {}).get("content") or "").strip()
