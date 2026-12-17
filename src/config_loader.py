"""YAML 配置文件加载工具（支持 config.local.yaml 本地覆盖与环境变量注入，避免泄露组员 API Key）"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    merged = dict(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(merged.get(k), dict):
            merged[k] = _deep_merge(merged[k], v)
        else:
            merged[k] = v
    return merged


def load_config(config_path: str | Path = "configs/config.yaml") -> Dict[str, Any]:
    path = Path(config_path)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    with path.open("r", encoding="utf-8") as f:
        cfg: Dict[str, Any] = yaml.safe_load(f) or {}

    # 1. 若存在同目录的 config.local.yaml（已被 .gitignore 忽略），自动覆盖默认配置
    local_path = path.parent / "config.local.yaml"
    if local_path.exists():
        with local_path.open("r", encoding="utf-8") as lf:
            local_cfg = yaml.safe_load(lf) or {}
        cfg = _deep_merge(cfg, local_cfg)

    # 2. 支持环境变量覆盖（优先级最高，方便 CI / 组员临时切换）
    gen = cfg.setdefault("generation", {})
    if os.environ.get("RAG_API_BASE_URL"):
        gen["base_url"] = os.environ["RAG_API_BASE_URL"].strip()
    if os.environ.get("RAG_API_KEY"):
        gen["api_key"] = os.environ["RAG_API_KEY"].strip()
    if os.environ.get("RAG_MODEL"):
        gen["model"] = os.environ["RAG_MODEL"].strip()

    return cfg


def resolve_path(rel_or_abs: str | Path) -> Path:
    p = Path(rel_or_abs)
    if p.is_absolute():
        return p
    return PROJECT_ROOT / p
