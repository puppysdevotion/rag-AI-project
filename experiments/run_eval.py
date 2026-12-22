"""一键复现必做对比实验脚本：BM25 vs Dense vs Hybrid+Rerank
自动计算题干全部建议指标：
  Recall@K、MRR、命中率、问答正确率、引用证据正确率、幻觉率、拒答准确率（含误拒/漏拒）、平均响应时间
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config_loader import resolve_path
from src.generation.llm_client import LocalOpenAIClient
from src.pipeline import DomainRAGPipeline
from src.schemas import DocumentChunk

JUDGE_SYSTEM_PROMPT = """你是一个严格、客观的 RAG 问答系统评测裁判。
请根据【标准答案】和【系统引用的原始证据】，对【系统回答】进行三项二元判定，严格返回 JSON：
{
  "answer_correct": true 或 false,
  "citation_supported": true 或 false,
  "has_hallucination": true 或 false,
  "reason": "不超过30字的简要理由"
}
判定标准：
1. answer_correct：系统回答的核心事实、数值、条件与标准答案一致则为 true；答非所问、数值错误或遗漏关键条件为 false。
2. citation_supported：系统引用的原始证据确实支撑系统回答中的关键结论为 true；引用无关或张冠李戴为 false。
3. has_hallucination：系统回答编造了原始证据中未提及的数值、规定或与证据矛盾的内容则为 true；严格忠实于证据则为 false。"""


def load_eval_set(path: Path) -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                items.append(json.loads(line))
    return items


def validate_eval_corpus(items: List[Dict[str, Any]], chunks: List[DocumentChunk]) -> None:
    by_doc: Dict[str, List[str]] = {}
    for chunk in chunks:
        by_doc.setdefault(chunk.doc_id, []).append(chunk.text)
    invalid = []
    for item in items:
        doc_ids = item.get("gold_doc_ids", [])
        related_docs = item.get("related_doc_ids", [])
        if (item["answerable"] and not doc_ids) or any(doc not in by_doc for doc in [*doc_ids, *related_docs]):
            invalid.append(f"{item['id']} 缺少目标文档")
            continue
        texts = [text for doc in doc_ids for text in by_doc[doc]]
        if any(not any(part in text for text in texts) for part in item.get("gold_evidence", [])):
            invalid.append(f"{item['id']} 缺少标注的证据文本")
    if invalid:
        raise ValueError("评测集与当前知识库不匹配。" + "、".join(invalid))


def compute_retrieval_metrics(
    retrieved_doc_ids: List[str], gold_doc_ids: List[str]
) -> Dict[str, float]:
    if not gold_doc_ids:
        return {"recall": 0.0, "mrr": 0.0, "hit": 0.0}
    gold_set = set(gold_doc_ids)
    hit_docs = set(retrieved_doc_ids) & gold_set
    recall = len(hit_docs) / len(gold_set)
    hit = 1.0 if hit_docs else 0.0
    mrr = 0.0
    for rank, did in enumerate(retrieved_doc_ids, start=1):
        if did in gold_set:
            mrr = 1.0 / rank
            break
    return {"recall": recall, "mrr": mrr, "hit": hit}


def _parse_judge_json(raw: str) -> Dict[str, Any]:
    text = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL).strip()
    m = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if m:
        try:
            data = json.loads(m.group(0))
            return {
                "answer_correct": bool(data.get("answer_correct", False)),
                "citation_supported": bool(data.get("citation_supported", False)),
                "has_hallucination": bool(data.get("has_hallucination", False)),
                "reason": str(data.get("reason", "")),
            }
        except json.JSONDecodeError:
            pass
    return {
        "answer_correct": False,
        "citation_supported": False,
        "has_hallucination": False,
        "reason": "judge_parse_failed",
    }


def judge_answer(
    llm: LocalOpenAIClient,
    question: str,
    gold_answer: str,
    pred_answer: str,
    citations: List[Dict[str, Any]],
) -> Dict[str, Any]:
    ev_text = "\n".join(
        f"[{c['index']}] ({c['doc_name']}): {c['snippet']}" for c in citations
    ) or "（无引用证据）"
    user_prompt = (
        f"【用户问题】\n{question}\n\n"
        f"【标准答案】\n{gold_answer}\n\n"
        f"【系统引用的原始证据】\n{ev_text}\n\n"
        f"【系统回答】\n{pred_answer}\n\n"
        "请严格按 JSON 输出判定结果。"
    )
    try:
        raw = llm.chat(
            messages=[
                {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.0,
            max_tokens=200,
        )
        return _parse_judge_json(raw)
    except Exception as exc:
        return {
            "answer_correct": False,
            "citation_supported": False,
            "has_hallucination": False,
            "reason": f"judge_error: {exc}",
        }


def evaluate_mode(
    pipeline: DomainRAGPipeline,
    eval_items: List[Dict[str, Any]],
    mode: str,
    retrieval_only: bool = False,
    use_judge: bool = True,
) -> Dict[str, Any]:
    records: List[Dict[str, Any]] = []
    answerable_metrics = []
    evidence_hits: List[bool] = []

    total_refusal_correct = 0
    false_refusals = 0
    missed_refusals = 0
    n_answerable = 0
    n_unanswerable = 0
    n_clarify = 0
    forwarded_clarify = 0

    answer_correct_cnt = 0
    citation_correct_cnt = 0
    hallucination_cnt = 0
    answered_total = 0
    latencies: List[float] = []

    for idx, item in enumerate(eval_items, start=1):
        q = item["question"]
        answerable = bool(item["answerable"])
        gold_docs = item.get("gold_doc_ids", [])
        gold_answer = item.get("gold_answer", "")
        gold_evidence = item.get("gold_evidence", [])

        if retrieval_only:
            t0 = time.perf_counter()
            retrieved = pipeline.retrievers[mode].search(q, top_k=pipeline.top_k)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            passed, _, _ = pipeline.generator.check_retrieval_gate(mode, retrieved)
            refused = not passed
            citations = []
            answer = ""
            missing_info = ""
            refusal_reason = "" if passed else "retrieval_below_threshold"
        else:
            resp = pipeline.ask(q, retrieval_mode=mode)
            retrieved = resp.retrieved_chunks
            elapsed_ms = resp.latency_ms.get("total_ms", 0.0)
            refused = resp.refused
            citations = [c.to_dict() for c in resp.citations]
            answer = resp.answer
            missing_info = resp.missing_info
            refusal_reason = resp.refusal_reason

        latencies.append(elapsed_ms)
        ret_doc_ids = [r.chunk.doc_id for r in retrieved]
        rm = compute_retrieval_metrics(ret_doc_ids, gold_docs)
        evidence_hit = None
        if answerable and gold_evidence:
            texts = [hit.chunk.text for hit in retrieved if hit.chunk.doc_id in gold_docs]
            evidence_hit = all(any(part in text for text in texts) for part in gold_evidence)
            evidence_hits.append(evidence_hit)

        judge_res: Dict[str, Any] = {
            "answer_correct": None,
            "citation_supported": None,
            "has_hallucination": None,
            "reason": "",
        }

        if answerable:
            n_answerable += 1
            answerable_metrics.append(rm)
            if refused:
                false_refusals += 1
                if not retrieval_only:
                    judge_res["answer_correct"] = False
                    judge_res["has_hallucination"] = False
            else:
                total_refusal_correct += 1
                answered_total += 1
                cited_docs = {
                    Path(c["doc_name"]).stem for c in citations if c.get("doc_name")
                }
                doc_cite_hit = bool(cited_docs & set(gold_docs))
                if not retrieval_only and use_judge:
                    judge_res = judge_answer(
                        pipeline.llm_client, q, gold_answer, answer, citations
                    )
                    if judge_res["answer_correct"]:
                        answer_correct_cnt += 1
                    if doc_cite_hit and judge_res["citation_supported"]:
                        citation_correct_cnt += 1
                    if judge_res["has_hallucination"]:
                        hallucination_cnt += 1
                else:
                    if doc_cite_hit:
                        citation_correct_cnt += 1
        elif retrieval_only and item.get("expected_action") == "clarify":
            n_clarify += 1
            forwarded_clarify += not refused
        else:
            n_unanswerable += 1
            if refused:
                total_refusal_correct += 1
                if not retrieval_only:
                    judge_res["has_hallucination"] = False
            else:
                missed_refusals += 1
                answered_total += 1
                if not retrieval_only:
                    hallucination_cnt += 1
                    judge_res["has_hallucination"] = True
                judge_res["reason"] = "不可回答样本通过门控" if retrieval_only else "不可回答样本未拒答"

        records.append(
            {
                "id": item["id"],
                "question": q,
                "question_type": item.get("question_type", ""),
                "expected_action": item.get("expected_action", "answer" if answerable else "refuse"),
                "answerable": answerable,
                "gold_doc_ids": gold_docs,
                "related_doc_ids": item.get("related_doc_ids", []),
                "gold_answer": gold_answer,
                "gold_evidence": gold_evidence,
                "expected_refusal": item.get("expected_refusal", ""),
                "expected_followup": item.get("expected_followup", ""),
                "source_clause": item.get("source_clause", ""),
                "retrieved_doc_ids": ret_doc_ids,
                "retrieved_chunk_ids": [hit.chunk.chunk_id for hit in retrieved],
                "top_norm_score": round(
                    max((r.norm_score for r in retrieved), default=0.0), 4
                ),
                "recall_at_k": round(rm["recall"], 4),
                "mrr": round(rm["mrr"], 4),
                "evidence_hit": evidence_hit,
                "refused": refused,
                "refusal_reason": refusal_reason,
                "answer": answer,
                "missing_info": missing_info,
                "citations": citations,
                "judge": judge_res,
                "latency_ms": round(elapsed_ms, 2),
            }
        )
        if not retrieval_only and idx % 10 == 0:
            print(f"  [{mode}] 已完成 {idx}/{len(eval_items)} 题...")

    avg_recall = sum(m["recall"] for m in answerable_metrics) / max(1, len(answerable_metrics))
    avg_mrr = sum(m["mrr"] for m in answerable_metrics) / max(1, len(answerable_metrics))
    hit_rate = sum(m["hit"] for m in answerable_metrics) / max(1, len(answerable_metrics))
    refusal_acc = total_refusal_correct / max(1, n_answerable + n_unanswerable)
    false_refusal_rate = false_refusals / max(1, n_answerable)
    missed_refusal_rate = missed_refusals / max(1, n_unanswerable)
    answer_acc = (
        answer_correct_cnt / max(1, n_answerable) if (not retrieval_only and use_judge) else 0.0
    )
    citation_acc = citation_correct_cnt / max(1, answered_total) if not retrieval_only else 0.0
    hallucination_rate = (
        hallucination_cnt / max(1, len(eval_items)) if not retrieval_only else 0.0
    )
    avg_latency_ms = sum(latencies) / max(1, len(latencies))

    return {
        "mode": mode,
        "retrieval_only": retrieval_only,
        "summary": {
            f"Recall@{pipeline.top_k}": round(avg_recall, 4),
            f"EvidenceHit@{pipeline.top_k}": round(sum(evidence_hits) / len(evidence_hits), 4) if evidence_hits else None,
            "MRR": round(avg_mrr, 4),
            "HitRate": round(hit_rate, 4),
            "AnswerAcc": round(answer_acc, 4) if use_judge and not retrieval_only else None,
            "CitationAcc": round(citation_acc, 4) if not retrieval_only else None,
            "HallucinationRate": round(hallucination_rate, 4) if use_judge and not retrieval_only else None,
            "RefusalAcc": round(refusal_acc, 4),
            "FalseRefusalRate": round(false_refusal_rate, 4),
            "MissedRefusalRate": round(missed_refusal_rate, 4),
            **({"ClarificationForwarded": forwarded_clarify, "ClarificationCount": n_clarify} if n_clarify else {}),
            "AvgLatencyMs": round(avg_latency_ms, 1),
        },
        "records": records,
    }


def format_markdown_table(results: List[Dict[str, Any]], top_k: int) -> str:
    def percent(value: float | None) -> str:
        return "—" if value is None else f"{value:.2%}"

    header = (
        f"| 检索方案 | 文档 Recall@{top_k} | 证据命中@{top_k} | MRR | 问答正确率 | 引用正确率 | 幻觉率 ↓ | 拒答准确率 | 误拒率 ↓ | 漏拒率 ↓ | 平均耗时 (ms) |\n"
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |"
    )
    rows = [header]
    for res in results:
        s = res["summary"]
        rows.append(
            f"| `{res['mode']}` | {s[f'Recall@{top_k}']:.2%} | {percent(s[f'EvidenceHit@{top_k}'])} | {s['MRR']:.4f} | "
            f"{percent(s['AnswerAcc'])} | {percent(s['CitationAcc'])} | {percent(s['HallucinationRate'])} | "
            f"{s['RefusalAcc']:.2%} | {s['FalseRefusalRate']:.2%} | {s['MissedRefusalRate']:.2%} | "
            f"{s['AvgLatencyMs']:.1f} |"
        )
    return "\n".join(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="运行三种检索方案全指标对比评测")
    parser.add_argument(
        "--modes",
        nargs="+",
        default=["bm25", "dense", "hybrid_rerank"],
        help="待对比的检索模式",
    )
    parser.add_argument(
        "--retrieval-only",
        action="store_true",
        help="仅评测检索与第一层阈值门控（不调用 LLM）",
    )
    parser.add_argument(
        "--no-judge",
        action="store_true",
        help="关闭 LLM-as-a-Judge（跳过问答正确率与细粒度幻觉率判定以加快速度）",
    )
    parser.add_argument("--dataset", type=Path, help="指定额外的 JSONL 评测题集")
    parser.add_argument("--output-dir", type=Path, help="指定本次评测的结果目录")
    args = parser.parse_args()

    pipeline = DomainRAGPipeline()
    with TemporaryDirectory(prefix="rag_policy_eval_") as scratch:
        pipeline.config["paths"]["processed_chunks_path"] = str(Path(scratch) / "chunks.jsonl")
        pipeline.build_knowledge_base(rebuild_chunks=True)

    eval_path = resolve_path(args.dataset or pipeline.config["paths"]["eval_data_path"])
    eval_items = load_eval_set(eval_path)
    validate_eval_corpus(eval_items, pipeline.chunks)
    print(
        f"加载评测集共 {len(eval_items)} 条样本 | 模式: {args.modes} | "
        f"LLM-as-a-Judge: {not args.no_judge and not args.retrieval_only}"
    )

    all_results = []
    for mode in args.modes:
        print(f"\n>>> 正在评测模式: {mode} ...")
        res = evaluate_mode(
            pipeline,
            eval_items,
            mode=mode,
            retrieval_only=args.retrieval_only,
            use_judge=not args.no_judge,
        )
        all_results.append(res)
        print(json.dumps(res["summary"], ensure_ascii=False, indent=2))

    out_dir = resolve_path(args.output_dir or pipeline.config["paths"]["results_dir"])
    if args.retrieval_only:
        out_dir /= "retrieval"
    out_dir.mkdir(parents=True, exist_ok=True)

    details_path = out_dir / "eval_details.json"
    details_path.write_text(
        json.dumps(all_results, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    md_table = format_markdown_table(all_results, pipeline.top_k)
    summary_path = out_dir / "summary.md"
    heading = "# 检索与可信拒答对比实验结果\n\n"
    context = f"题集 `{eval_path.name}`，共 {len(eval_items)} 题。证据命中要求标注的证据串均出现在目标文档的召回片段中。\n\n"
    if args.retrieval_only:
        context += "本次只测检索和第一层门控。拒答统计描述门控行为，问答、引用和幻觉指标未测。\n\n"
        if n_clarify := all_results[0]["summary"].get("ClarificationCount"):
            context += f"{n_clarify} 道追问题单独统计放行数，详见逐题记录和汇总字段 `ClarificationForwarded`。\n\n"
    elif args.no_judge:
        context += "本次关闭模型裁判，引用正确率只检查是否引用了目标文档。\n\n"
    summary_path.write_text(heading + context + md_table + "\n", encoding="utf-8")

    print("\n================ 实验结果汇总 ================\n")
    print(md_table)
    print(f"\n详细结果已保存至: {details_path}")
    print(f"Markdown 报告表已保存至: {summary_path}")


if __name__ == "__main__":
    main()
