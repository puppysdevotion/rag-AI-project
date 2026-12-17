"""证据引用解析与双层可信拒答生成器（成员4负责后续迭代优化）"""

from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Tuple

from src.generation.llm_client import LocalOpenAIClient
from src.generation.prompts import build_qa_messages
from src.schemas import CitationItem, QAResponse, RetrievedChunk


def _extract_json_block(raw_text: str) -> Dict[str, Any] | None:
    """容错解析 LLM 输出的 JSON（支持 ```json ... ``` 包裹或思维链后附 JSON）"""
    text = raw_text.strip()
    # 去除可能存在的 <think>...</think> 推理标签
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()

    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL)
    if fenced:
        try:
            return json.loads(fenced.group(1))
        except json.JSONDecodeError:
            pass

    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        try:
            return json.loads(text[start : end + 1])
        except json.JSONDecodeError:
            pass
    return None


def _extract_inline_citations(text: str, max_idx: int) -> List[int]:
    """从回答正文中提取合法的 [1], [2] 引用编号，过滤越界编号"""
    found = [int(m) for m in re.findall(r"\[(\d+)\]", text)]
    valid: List[int] = []
    for idx in found:
        if 1 <= idx <= max_idx and idx not in valid:
            valid.append(idx)
    return valid


class GroundedAnswerGenerator:
    """实现两层可信拒答 + 行内证据引用校验"""

    def __init__(
        self,
        llm_client: LocalOpenAIClient,
        temperature: float = 0.1,
        max_tokens: int = 800,
        enable_retrieval_gate: bool = True,
        score_thresholds: Dict[str, float] | None = None,
        require_valid_citation: bool = True,
    ) -> None:
        self.llm = llm_client
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.enable_retrieval_gate = enable_retrieval_gate
        self.score_thresholds = score_thresholds or {
            "bm25": 0.18,
            "dense": 0.18,
            "hybrid_rerank": 0.22,
        }
        self.require_valid_citation = require_valid_citation

    def _build_citations(
        self, indices: List[int], retrieved: List[RetrievedChunk]
    ) -> List[CitationItem]:
        items: List[CitationItem] = []
        for idx in indices:
            if 1 <= idx <= len(retrieved):
                rc = retrieved[idx - 1]
                ch = rc.chunk
                items.append(
                    CitationItem(
                        index=idx,
                        chunk_id=ch.chunk_id,
                        doc_name=ch.doc_name,
                        section=ch.section,
                        page=ch.page,
                        snippet=ch.text,
                        norm_score=rc.norm_score,
                    )
                )
        return items

    def check_retrieval_gate(
        self, retrieval_mode: str, retrieved: List[RetrievedChunk]
    ) -> Tuple[bool, float, float]:
        """第一层拒答门控：检查最高归一化检索分数是否达到阈值"""
        threshold = float(self.score_thresholds.get(retrieval_mode, 0.2))
        top_score = max((r.norm_score for r in retrieved), default=0.0)
        if not self.enable_retrieval_gate:
            return True, top_score, threshold
        return (len(retrieved) > 0 and top_score >= threshold), top_score, threshold

    def generate(
        self,
        question: str,
        retrieval_mode: str,
        retrieved: List[RetrievedChunk],
    ) -> QAResponse:
        # 第一层：检索置信度门控
        passed, top_score, threshold = self.check_retrieval_gate(
            retrieval_mode, retrieved
        )
        if not passed:
            return QAResponse(
                question=question,
                retrieval_mode=retrieval_mode,
                answer=(
                    "抱歉，当前知识库中未检索到与您的问题足够相关的规章依据"
                    f"（最高相关性得分 {top_score:.2f} < 阈值 {threshold:.2f}），"
                    "为避免编造信息，系统暂不作答。"
                ),
                refused=True,
                refusal_reason="retrieval_below_threshold",
                missing_info="请确认该问题属于当前知识库覆盖范围，或补充更具体的规章名称、学位类型/关键词后重试。",
                citations=[],
                retrieved_chunks=retrieved,
            )

        # 第二层：LLM 基于编号证据生成 + 忠实度拒答约束
        messages = build_qa_messages(question, retrieved)
        raw_output = self.llm.chat(
            messages=messages,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
        )

        parsed = _extract_json_block(raw_output)
        if parsed is not None:
            can_answer = bool(parsed.get("can_answer", True))
            answer = str(parsed.get("answer", "")).strip()
            missing_info = str(parsed.get("missing_info", "")).strip()
            raw_cites = parsed.get("citations", [])
            cite_indices: List[int] = []
            if isinstance(raw_cites, list):
                for c in raw_cites:
                    if isinstance(c, int) and 1 <= c <= len(retrieved) and c not in cite_indices:
                        cite_indices.append(c)
            # 同时合并正文中实际出现的 [n] 编号
            for idx in _extract_inline_citations(answer, len(retrieved)):
                if idx not in cite_indices:
                    cite_indices.append(idx)
        else:
            # 回退解析：非 JSON 输出时提取正文与引用
            answer = re.sub(r"<think>.*?</think>", "", raw_output, flags=re.DOTALL).strip()
            refusal_keywords = ("证据不足", "无法回答", "未提及", "没有相关规定", "无法确定")
            can_answer = not any(kw in answer for kw in refusal_keywords)
            missing_info = "" if can_answer else "请补充更多上下文条件或具体制度名称。"
            cite_indices = _extract_inline_citations(answer, len(retrieved))

        if not can_answer:
            return QAResponse(
                question=question,
                retrieval_mode=retrieval_mode,
                answer=answer or "现有知识库证据不足，无法准确回答该问题。",
                refused=True,
                refusal_reason="llm_insufficient_evidence",
                missing_info=missing_info or "请补充具体适用对象、年份或相关条款名称。",
                citations=[],
                retrieved_chunks=retrieved,
                raw_llm_output=raw_output,
            )

        # 后置引用校验：防止模型无依据作答
        if self.require_valid_citation and not cite_indices:
            return QAResponse(
                question=question,
                retrieval_mode=retrieval_mode,
                answer="系统未能将回答绑定到有效的原始证据片段，为保证可信度，本次回答已降级拒答。",
                refused=True,
                refusal_reason="missing_valid_citation",
                missing_info="请尝试换一种更具体的问法，或检查知识库是否包含对应条款。",
                citations=[],
                retrieved_chunks=retrieved,
                raw_llm_output=raw_output,
            )

        citations = self._build_citations(cite_indices, retrieved)
        return QAResponse(
            question=question,
            retrieval_mode=retrieval_mode,
            answer=answer,
            refused=False,
            refusal_reason="",
            missing_info="",
            citations=citations,
            retrieved_chunks=retrieved,
            raw_llm_output=raw_output,
        )
