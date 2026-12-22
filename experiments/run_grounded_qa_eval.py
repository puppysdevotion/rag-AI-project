"""复现可信拒答的门控曲线与陷阱题对照实验。默认仅运行本地检索。"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import subprocess
import sys
import time
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
SOURCE_ROOT = Path(os.environ.get("RAG_GROUNDED_QA_SOURCE_ROOT", ROOT))
sys.path.insert(0, str(SOURCE_ROOT))

from src.pipeline import DomainRAGPipeline
from src.schemas import DocumentChunk, RetrievedChunk

DATASET = ROOT / "data/eval/grounded_qa_traps.jsonl"
MODE = "hybrid_rerank"
BASELINE = "261189f5ba348e19cfa432a5c6cc1cbbf697fa7a"
THRESHOLDS = (0.0, 0.15, 0.22, 0.30, 0.35, 0.40, 0.45, 0.50)


def load_cases(dataset: Path) -> list[dict]:
    return [json.loads(line) for line in dataset.read_text(encoding="utf-8").splitlines() if line.strip()]


def collect_answers(
    pipeline: DomainRAGPipeline, cases: list[dict], evidence: list[list[RetrievedChunk]]
) -> list[dict]:
    records = []
    for case, hits in zip(cases, evidence, strict=True):
        started = time.perf_counter()
        response = pipeline.generator.generate(case["question"], MODE, hits)
        records.append({
            "id": case["id"],
            "answer": response.answer,
            "refused": response.refused,
            "reason": response.refusal_reason,
            "missing_info": response.missing_info,
            "citations": [item.to_dict() for item in response.citations],
            "generation_ms": round((time.perf_counter() - started) * 1000, 2),
        })
    return records


def run_baseline(ref: str, config: Path, dataset: Path, evidence: Path, destination: Path, directory: Path) -> list[dict]:
    archive = subprocess.check_output(["git", "archive", "--format=zip", ref, "src"], cwd=ROOT)
    source = directory / "baseline"
    with ZipFile(io.BytesIO(archive)) as zip_file:
        zip_file.extractall(source)
    subprocess.run(
        [sys.executable, "-B", str(Path(__file__).resolve()), "--config", str(config), "--dataset", str(dataset),
         "--_baseline-evidence", str(evidence), "--_baseline-output", str(destination)],
        env={**os.environ, "RAG_GROUNDED_QA_SOURCE_ROOT": str(source)},
        cwd=ROOT,
        check=True,
    )
    return json.loads(destination.read_text(encoding="utf-8"))


def refusal_rates(cases: list[dict], passed: list[bool]) -> tuple[float, float]:
    answerable = [accepted for case, accepted in zip(cases, passed, strict=True) if case["answerable"]]
    unanswerable = [accepted for case, accepted in zip(cases, passed, strict=True) if not case["answerable"]]
    return answerable.count(False) / len(answerable), unanswerable.count(True) / len(unanswerable)


def make_curve(
    pipeline: DomainRAGPipeline, cases: list[dict], evidence: list[list[RetrievedChunk]]
) -> tuple[list[dict], list[dict]]:
    from src.generation.answer_generator import MarginGate, retrieval_gate_scores

    policy = MarginGate(**pipeline.config["refusal"]["margin_gates"][MODE])
    scores = []
    for retrieved in evidence:
        score, margin = retrieval_gate_scores(retrieved)
        scores.append((bool(retrieved), score, margin))

    def passes(threshold: float, dynamic: bool) -> list[bool]:
        if threshold == 0.0:
            return [True] * len(scores)
        gate = MarginGate(threshold, policy.min_margin, policy.adjustment)
        return [
            exists and score >= (gate.threshold(margin) if dynamic else threshold)
            for exists, score, margin in scores
        ]

    static_default = pipeline.generator.score_thresholds[MODE]
    clarify = [case.get("expected_action") == "clarify" for case in cases]
    rate_cases = [case for case, needs in zip(cases, clarify, strict=True) if not needs]
    curve = []
    for threshold in sorted(set(THRESHOLDS) | {static_default, policy.base_threshold}):
        static_result, dynamic_result = passes(threshold, False), passes(threshold, True)
        point = {"threshold": threshold}
        for label, decisions in (("static", static_result), ("dynamic", dynamic_result)):
            point[label] = refusal_rates(rate_cases, [passed for passed, needs in zip(decisions, clarify, strict=True) if not needs])
            if any(clarify):
                point[label + "_clarify_pass"] = sum(passed and needs for passed, needs in zip(decisions, clarify, strict=True))
        curve.append(point)
    details = [
        {"id": case["id"], "expected_action": case.get("expected_action", "answer" if case["answerable"] else "refuse"),
         "top_score": round(score, 4), "margin": None if margin is None else round(margin, 4),
         "static_pass": static_pass, "dynamic_pass": dynamic_pass}
        for case, (_, score, margin), static_pass, dynamic_pass in zip(
            cases, scores, passes(static_default, False), passes(policy.base_threshold, True), strict=True
        )
    ]
    return curve, details


def curve_svg(points: list[dict], cases: int) -> str:
    left, right, top, bottom = 82, 738, 65, 350
    end = points[-1]["threshold"]
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="800" height="445" viewBox="0 0 800 445" role="img">',
        f'<title>Retrieval gate error rates on {cases} policy questions</title>',
        '<rect width="800" height="445" fill="white"/>',
        '<g font-family="Arial, sans-serif" fill="#182744" font-size="13">',
        '<text x="82" y="28" font-size="19" font-weight="bold">Retrieval gate error rates</text>',
        f'<text x="82" y="49">{cases} policy questions · hybrid rerank · retrieval only</text>',
    ]
    for rate in (0, 0.25, 0.5, 0.75, 1):
        y = bottom - rate * (bottom - top)
        parts.append(f'<path d="M{left} {y}H{right}" stroke="#dbe4ee"/>')
        parts.append(f'<text x="70" y="{y + 4}" text-anchor="end">{rate:.0%}</text>')
    for point in points:
        threshold = point["threshold"]
        x = left + threshold / end * (right - left)
        parts.append(f'<text x="{x:.1f}" y="373" text-anchor="middle">{threshold:.2f}</text>')
    parts.append('<text x="410" y="397" text-anchor="middle">Base score threshold</text>')
    for i, (policy, metric, label, color, dash) in enumerate((
        ("static", 0, "Static false refusal", "#27649a", "none"),
        ("static", 1, "Static missed refusal", "#a84e19", "none"),
        ("dynamic", 0, "Dynamic false refusal", "#27649a", "5 5"),
        ("dynamic", 1, "Dynamic missed refusal", "#a84e19", "5 5"),
    )):
        positions = [
            (left + p["threshold"] / end * (right - left), bottom - p[policy][metric] * (bottom - top))
            for p in points
        ]
        coordinates = " ".join(f"{x:.1f},{y:.1f}" for x, y in positions)
        parts.append(f'<polyline points="{coordinates}" fill="none" stroke="{color}" stroke-width="2.5" stroke-dasharray="{dash}"/>')
        x = 64 + 185 * i
        parts.append(f'<path d="M{x} 422h19" stroke="{color}" stroke-width="2.5" stroke-dasharray="{dash}"/>')
        parts.append(f'<text x="{x + 24}" y="426">{label}</text>')
    parts.append("</g></svg>")
    return "\n".join(parts) + "\n"


def write_report(out: Path, cases: list[dict], curve: list[dict], details: list[dict], live: dict, metadata: dict) -> None:
    def cell(value: str) -> str:
        return value.replace("|", "\\|").replace("\n", "<br>")

    clarify_count = sum(case.get("expected_action") == "clarify" for case in cases)
    headings = "| 基础阈值 | 静态误拒 | 静态漏拒 | 分差误拒 | 分差漏拒 |"
    separator = "| ---: | ---: | ---: | ---: | ---: |"
    if clarify_count:
        headings += " 静态放行追问题 | 分差放行追问题 |"
        separator += " ---: | ---: |"
    lines = [
        "# 可信拒答门控对比", "",
        f"语料为 {metadata['documents']} 份规章，共 {metadata['chunks']} 个片段。"
        f"使用 `{MODE}`、Top-{metadata['top_k']} 和 {metadata['tokenizer']} 分词。"
        f"评测集 `{metadata['dataset']}` 共 {len(cases)} 题。门控表记录调用模型之前的放行决定。", "",
        "![第一层门控的阈值权衡曲线](threshold_tradeoff.svg)", "",
    ]
    if clarify_count:
        lines += [f"门控误拒以可答题为分母，漏拒以明确应拒题为分母。{clarify_count} 道追问题单独统计进入生成阶段的数量。", ""]
    lines += [headings, separator]
    for point in curve:
        rates = (*point["static"], *point["dynamic"])
        values = [f"{rate:.2%}" for rate in rates]
        if clarify_count:
            values += [f"{point[label + '_clarify_pass']}/{clarify_count}" for label in ("static", "dynamic")]
        lines.append(f"| {point['threshold']:.2f} | " + " | ".join(values) + " |")
    lines += ["", "## 逐题门控", "", "静态门控使用当前的静态阈值，分差门控使用单独标定的基础阈值。", "",
              "| 题号 | 预期行为 | 标注 | 静态门控 | 分差门控 |",
              "| --- | --- | --- | --- | --- |"]
    actions = {"answer": "回答", "clarify": "追问", "refuse": "拒答"}
    for case, detail in zip(cases, details, strict=True):
        old = "放行" if detail["static_pass"] else "拒答"
        new = "放行" if detail["dynamic_pass"] else "拒答"
        expected = case["gold_answer"] or case.get("expected_followup") or case.get("expected_refusal", "")
        lines.append(f"| {case['id']} | {actions[detail['expected_action']]} | {cell(expected)} | {old} | {new} |")
    lines += ["", "## 真实模型逐题对比", ""]
    if live:
        if clarify_count:
            lines += ["此处的端到端漏拒包含对应拒或应追问题直接作答的情况。追问是否准确需要核对下面的逐题输出。", ""]
        lines += ["| 方案 | 误拒 | 漏拒 | 平均生成耗时（ms） |", "| --- | ---: | ---: | ---: |"]
        variants = (("baseline", "基线实现"), ("static", "当前实现（静态门控）"), ("dynamic", "当前实现（分差门控对照）"))
        for key, label in variants:
            records = live[key]
            false_refusal, missed_refusal = refusal_rates(cases, [not record["refused"] for record in records])
            mean_ms = sum(record["generation_ms"] for record in records) / len(records)
            lines.append(f"| {label} | {false_refusal:.2%} | {missed_refusal:.2%} | {mean_ms:.1f} |")
        lines += ["", "| 题号 | " + " | ".join(label for _, label in variants) + " |", "| --- | --- | --- | --- |"]
        for old, static, dynamic in zip(live["baseline"], live["static"], live["dynamic"], strict=True):
            cells = [cell(record["answer"] + " " + record["missing_info"]) for record in (old, static, dynamic)]
            lines.append(f"| {old['id']} | " + " | ".join(cells) + " |")
    else:
        lines.append("本次运行仅测第一层门控。端到端生成、拒答和引用表现需在模型服务可用后运行 `--with-model`。")
    out.mkdir(parents=True, exist_ok=True)
    (out / "threshold_tradeoff.svg").write_text(curve_svg(curve, len(cases)), encoding="utf-8")
    (out / "comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (out / "details.json").write_text(
        json.dumps({"metadata": metadata, "curve": curve, "gate": details, "live": live}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/config.yaml")
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "experiments/results/grounded_qa/trap_eval")
    parser.add_argument("--with-model", action="store_true", help="用同一批证据运行真实模型对照实验")
    parser.add_argument("--baseline-ref", default=BASELINE)
    parser.add_argument("--_baseline-evidence", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--_baseline-output", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    config = args.config.resolve()
    pipeline = DomainRAGPipeline(config)
    dataset = args.dataset.resolve()
    cases = load_cases(dataset)
    if args._baseline_evidence:
        snapshot = json.loads(args._baseline_evidence.read_text(encoding="utf-8"))
        evidence = [
            [RetrievedChunk(**{**item, "chunk": DocumentChunk.from_dict(item["chunk"])}) for item in hits]
            for hits in snapshot
        ]
        records = collect_answers(pipeline, cases, evidence)
        args._baseline_output.write_text(json.dumps(records, ensure_ascii=False), encoding="utf-8")
        return

    from src.retrieval.tokenizer import _HAS_JIEBA

    with TemporaryDirectory(prefix="rag_grounded_qa_") as scratch:
        directory = Path(scratch)
        chunks = directory / "chunks.jsonl"
        pipeline.config["paths"]["processed_chunks_path"] = str(chunks)
        count = pipeline.build_knowledge_base(rebuild_chunks=True)
        doc_ids = {chunk.doc_id for chunk in pipeline.chunks}
        missing_cases = [case["id"] for case in cases if not set(case["gold_doc_ids"]) <= doc_ids]
        if missing_cases:
            raise ValueError(f"当前知识库缺少陷阱题指定的制度文件，涉及题号 {', '.join(missing_cases)}")
        metadata = {
            "baseline_ref": args.baseline_ref,
            "dataset": dataset.name,
            "documents": len(doc_ids),
            "chunks": count,
            "chunks_sha256": hashlib.sha256(chunks.read_bytes()).hexdigest(),
            "tokenizer": "jieba" if _HAS_JIEBA else "正则回退",
            "top_k": pipeline.top_k,
            "ingestion": pipeline.config["ingestion"],
            "static_threshold": pipeline.generator.score_thresholds[MODE],
            "margin_gate": pipeline.config["refusal"]["margin_gates"][MODE],
        }
        evidence = [pipeline.retrievers[MODE].search(case["question"], top_k=pipeline.top_k) for case in cases]
        curve, details = make_curve(pipeline, cases, evidence)
        live = {}
        if args.with_model:
            from src.generation.answer_generator import MarginGate

            snapshot = directory / "evidence.json"
            snapshot.write_text(json.dumps([[asdict(item) for item in hits] for hits in evidence]), encoding="utf-8")
            live["baseline"] = run_baseline(args.baseline_ref, config, dataset, snapshot, directory / "baseline.json", directory)
            pipeline.generator.margin_gates = {}
            live["static"] = collect_answers(pipeline, cases, evidence)
            pipeline.generator.margin_gates = {MODE: MarginGate(**pipeline.config["refusal"]["margin_gates"][MODE])}
            live["dynamic"] = collect_answers(pipeline, cases, evidence)
    write_report(args.output_dir, cases, curve, details, live, metadata)
    print(f"{count} chunks, {len(cases)} cases. Results: {args.output_dir}")


if __name__ == "__main__":
    main()
