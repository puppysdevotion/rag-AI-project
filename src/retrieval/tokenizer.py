"""中英文通用分词工具（优先使用 jieba，未安装时自动回退到纯正则分词）"""

from __future__ import annotations

import re
from typing import List

try:
    import jieba

    _HAS_JIEBA = True
except ImportError:
    _HAS_JIEBA = False

STOPWORDS = {
    "的", "了", "在", "是", "我", "有", "和", "就", "不", "人", "都", "一",
    "一个", "上", "也", "很", "到", "说", "要", "去", "你", "会", "着",
    "没有", "看", "好", "自己", "这", "吗", "呢", "啊", "吧", "请问",
    "什么", "怎么", "多少", "可以", "能否", "一下", "如果", "以及",
}


def tokenize(text: str) -> List[str]:
    text = text.lower().strip()
    if not text:
        return []

    tokens: List[str] = []
    if _HAS_JIEBA:
        raw_tokens = jieba.lcut(text)
        for tok in raw_tokens:
            tok = tok.strip()
            if not tok or tok in STOPWORDS:
                continue
            if re.match(r"^[\u4e00-\u9fff0-9a-zA-Z]+$", tok):
                tokens.append(tok)
    else:
        # 零依赖回退：英文/数字按词切，中文按单字+双字切分
        parts = re.findall(r"[a-z0-9]+|[\u4e00-\u9fff]+", text)
        for part in parts:
            if re.match(r"^[a-z0-9]+$", part):
                tokens.append(part)
            else:
                chars = [c for c in part if c not in STOPWORDS]
                tokens.extend(chars)
                for i in range(len(part) - 1):
                    bg = part[i : i + 2]
                    if bg not in STOPWORDS:
                        tokens.append(bg)
    return tokens
