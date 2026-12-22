"""证据引用解析与双层可信拒答生成器（成员4负责后续迭代优化）"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any, Dict, Iterator, List, Tuple

from src.generation.llm_client import LocalOpenAIClient
from src.generation.prompts import VERIFICATION_PROMPT, build_qa_messages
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


INLINE_CITATION = re.compile(r"\[([0-9]+)\]")
SENTENCE_END = re.compile(r"(?:[。！？!?]+|\.(?=\s|$|\[[0-9]+\]))(?:[ \t]*\[[0-9]+\])*")


def _inline_citations(text: str, max_idx: int) -> Tuple[List[int], bool]:
    allowed = {str(idx): idx for idx in range(1, max_idx + 1)}
    tokens = INLINE_CITATION.findall(text)
    indices = list(dict.fromkeys(allowed[token] for token in tokens if token in allowed))
    return indices, all(token in allowed for token in tokens)


def _sentences(answer: str) -> Iterator[str]:
    for line in answer.splitlines():
        line = re.sub(r"^\s*(?:[-*]|[0-9]+[.)])\s+", "", line)
        start = 0
        for boundary in SENTENCE_END.finditer(line):
            yield line[start:boundary.end()]
            start = boundary.end()
        if start < len(line):
            yield line[start:]


@dataclass(frozen=True)
class MarginGate:
    base_threshold: float
    min_margin: float
    adjustment: float

    def __post_init__(self) -> None:
        if not all(0 <= value <= 1 for value in (self.base_threshold, self.min_margin, self.adjustment)):
            raise ValueError("分差门控参数必须在 [0, 1] 范围内")

    def threshold(self, margin: float | None) -> float:
        if margin is None:
            return self.base_threshold
        if margin < self.min_margin:
            return min(1.0, self.base_threshold + self.adjustment)
        return max(0.0, self.base_threshold - self.adjustment)


def retrieval_gate_scores(retrieved: List[RetrievedChunk]) -> Tuple[float, float | None]:
    if not retrieved:
        return 0.0, None
    leader = max(retrieved, key=lambda item: item.norm_score)
    next_score = max(
        (item.norm_score for item in retrieved if item.chunk.doc_id != leader.chunk.doc_id),
        default=None,
    )
    margin = None if next_score is None else leader.norm_score - next_score
    return leader.norm_score, margin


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
        verify_claims: bool = False,
        margin_gates: Dict[str, MarginGate] | None = None,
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
        self.verify_claims = verify_claims
        self.margin_gates = margin_gates or {}

    def _check_claims(
        self, answer: str, retrieved: List[RetrievedChunk]
    ) -> str:
        claims = []
        for sentence in _sentences(answer):
            claim = INLINE_CITATION.sub("", sentence).strip()
            if not any(char.isalnum() for char in claim):
                continue
            indices, valid = _inline_citations(sentence, len(retrieved))
            if not indices or not valid:
                return "missing_valid_citation"
            claims.append({
                "id": len(claims) + 1,
                "claim": claim,
                "evidence": [
                    {
                        "citation": idx,
                        "document": retrieved[idx - 1].chunk.doc_name,
                        "section": retrieved[idx - 1].chunk.section,
                        "text": retrieved[idx - 1].chunk.text,
                    }
                    for idx in indices
                ],
            })
        if not claims:
            return "missing_valid_citation"

        try:
            raw = self.llm.chat(
                messages=[
                    {"role": "system", "content": VERIFICATION_PROMPT},
                    {"role": "user", "content": json.dumps(claims, ensure_ascii=False)},
                ],
                temperature=0.0,
                max_tokens=self.max_tokens,
            )
        except (RuntimeError, OSError, ValueError):
            return "citation_verification_failed"
        parsed = _extract_json_block(raw) or {}
        verdicts = parsed.get("verdicts")
        if not isinstance(verdicts, list) or len(verdicts) != len(claims):
            return "citation_verification_failed"
        by_id = {}
        for verdict in verdicts:
            if (
                not isinstance(verdict, dict)
                or type(verdict.get("id")) is not int
                or type(verdict.get("supported")) is not bool
            ):
                return "citation_verification_failed"
            by_id[verdict["id"]] = verdict["supported"]
        if by_id.keys() != set(range(1, len(claims) + 1)):
            return "citation_verification_failed"
        return "" if all(by_id.values()) else "citation_not_supported"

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
                        source_url=str(ch.metadata.get("source_url") or ""),
                        location=ch.evidence_location,
                    )
                )
        return items

    def check_retrieval_gate(
        self, retrieval_mode: str, retrieved: List[RetrievedChunk]
    ) -> Tuple[bool, float, float]:
        """返回门控结果、最高检索分和本次实际使用的阈值。"""
        threshold = float(self.score_thresholds.get(retrieval_mode, 0.2))
        top_score, margin = retrieval_gate_scores(retrieved)
        if not self.enable_retrieval_gate:
            return True, top_score, threshold
        if gate := self.margin_gates.get(retrieval_mode):
            threshold = gate.threshold(margin)
        return bool(retrieved) and top_score >= threshold, top_score, threshold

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
            detail = (
                f"最高相关性得分 {top_score:.2f}，本次门槛 {threshold:.2f}"
                if retrieved else "未检索到规章片段"
            )
            return QAResponse(
                question=question,
                retrieval_mode=retrieval_mode,
                answer=(
                    "抱歉，当前知识库中未检索到与您的问题足够相关的规章依据"
                    f"（{detail}），"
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
            can_answer = parsed.get("can_answer") is True
            answer = parsed["answer"].strip() if isinstance(parsed.get("answer"), str) else ""
            missing_info = parsed["missing_info"].strip() if isinstance(parsed.get("missing_info"), str) else ""
            missing_kind = parsed.get("missing_kind")
            raw_cites = parsed.get("citations", [])
        else:
            # 回退解析：非 JSON 输出时提取正文与引用
            answer = re.sub(r"<think>.*?</think>", "", raw_output, flags=re.DOTALL).strip()
            refusal_keywords = ("证据不足", "无法回答", "未提及", "没有相关规定", "无法确定")
            can_answer = not any(kw in answer for kw in refusal_keywords)
            missing_info = ""
            missing_kind = None
            raw_cites = None

        if not can_answer:
            refusal_answer = "现有知识库证据不足，无法准确回答该问题。"
            if missing_kind == "question_context" and missing_info:
                refusal_answer = "还需要确认适用条件，才能依据规章回答。"
                missing_info = missing_info.rstrip("。！？?!") + "？"
            return QAResponse(
                question=question,
                retrieval_mode=retrieval_mode,
                answer=refusal_answer,
                refused=True,
                refusal_reason="llm_insufficient_evidence",
                missing_info=missing_info or "如有对应的规章文件或条款，请提供后重试。",
                citations=[],
                retrieved_chunks=retrieved,
                raw_llm_output=raw_output,
            )

        cite_indices, valid_inline = _inline_citations(answer, len(retrieved))
        valid_metadata = parsed is None or (
            isinstance(raw_cites, list)
            and all(type(idx) is int for idx in raw_cites)
            and set(raw_cites) == set(cite_indices)
        )
        refusal_reason = ""
        if not answer or (
            self.require_valid_citation and not (cite_indices and valid_inline and valid_metadata)
        ):
            refusal_reason = "missing_valid_citation"
        elif self.verify_claims:
            refusal_reason = self._check_claims(answer, retrieved)

        if refusal_reason:
            refusal_answers = {
                "missing_valid_citation": "系统未能将回答绑定到有效的原始证据片段。",
                "citation_not_supported": "引用的规章无法支持回答中的全部关键结论。",
                "citation_verification_failed": "系统暂时无法完成引用证据核查。",
            }
            return QAResponse(
                question=question,
                retrieval_mode=retrieval_mode,
                answer=refusal_answers[refusal_reason],
                refused=True,
                refusal_reason=refusal_reason,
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
