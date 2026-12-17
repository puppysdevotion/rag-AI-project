"""带证据引用与可信拒答约束的 Prompt 模板（成员4可在此持续优化）"""

from __future__ import annotations

from typing import Dict, List

from src.schemas import RetrievedChunk

SYSTEM_PROMPT = """你是一个严谨的领域知识库问答助手。你必须严格遵守以下规则：
1. 只能依据下方【参考证据】中的事实回答问题，严禁使用外部常识编造、推测或补充未在证据中出现的数值、条件和规定。
2. 当证据足以回答问题时，你必须在回答的每条关键事实后用方括号标注证据编号，例如：[1]、[2]。不得编造不存在的编号。
3. 当【参考证据】与问题无关，或缺少关键信息无法得出确切结论时，你必须拒答：将 can_answer 设为 false，在 answer 中明确说明“现有知识库证据不足，无法准确回答该问题”，并在 missing_info 中提示用户需要补充哪些信息（如具体年级、学位类型、政策年份或相关文件）。
4. 请严格输出合法 JSON，不要输出多余的 Markdown 解释文字，格式如下：
{
  "can_answer": true 或 false,
  "answer": "基于证据的回答（含[1]等行内引用）或拒答说明",
  "citations": [1, 2],
  "missing_info": "若无法回答，提示用户补充的信息；可回答则为空字符串"
}"""


def format_evidence_context(retrieved: List[RetrievedChunk]) -> str:
    blocks: List[str] = []
    for idx, item in enumerate(retrieved, start=1):
        ch = item.chunk
        header = f"[{idx}] 来源：{ch.doc_name} | 章节：{ch.section} | 页码：第{ch.page}页"
        blocks.append(f"{header}\n{ch.text}")
    return "\n\n".join(blocks)


def build_qa_messages(
    question: str, retrieved: List[RetrievedChunk]
) -> List[Dict[str, str]]:
    context = format_evidence_context(retrieved)
    user_prompt = (
        f"【参考证据】\n{context}\n\n"
        f"【用户问题】\n{question}\n\n"
        "请严格按照 JSON 格式输出回答、引用编号列表及是否可信拒答。"
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]
