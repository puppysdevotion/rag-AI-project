"""失败案例自动导出脚本（覆盖误拒、漏拒/幻觉、检索漏召回、回答错误等全部类型）"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config_loader import load_config, resolve_path


def main() -> None:
    cfg = load_config()
    results_dir = resolve_path(cfg["paths"]["results_dir"])
    details_path = results_dir / "eval_details.json"
    if not details_path.exists():
        print("请先运行 `python experiments/run_eval.py` 生成评测结果。")
        return

    all_results = json.loads(details_path.read_text(encoding="utf-8"))
    lines = ["# 典型失败案例导出与分析素材\n"]

    for mode_res in all_results:
        mode = mode_res["mode"]
        lines.append(f"## 模式：`{mode}`\n")
        found = 0
        for rec in mode_res["records"]:
            judge = rec.get("judge", {}) or {}
            is_false_refusal = rec["answerable"] and rec["refused"]
            is_missed_refusal = (not rec["answerable"]) and (not rec["refused"])
            is_retrieval_miss = rec["answerable"] and rec["recall_at_k"] < 1.0
            is_wrong_answer = rec["answerable"] and (not rec["refused"]) and (judge.get("answer_correct") is False)
            is_hallucination = bool(judge.get("has_hallucination"))

            if any([is_false_refusal, is_missed_refusal, is_retrieval_miss, is_wrong_answer, is_hallucination]):
                found += 1
                tags = []
                if is_false_refusal:
                    tags.append("误拒答")
                if is_missed_refusal:
                    tags.append("漏拒答")
                if is_retrieval_miss:
                    tags.append("检索未命中")
                if is_wrong_answer:
                    tags.append("回答错误")
                if is_hallucination:
                    tags.append("幻觉")
                lines.append(f"- **[{rec['id']}] {' / '.join(tags)}**（类型：`{rec.get('question_type', '')}`）：{rec['question']}")
                lines.append(
                    f"  - 标准文档：`{rec['gold_doc_ids']}` | 召回文档：`{rec['retrieved_doc_ids']}` | 最高分：`{rec['top_norm_score']}`"
                )
                lines.append(
                    f"  - 是否拒答：`{rec['refused']}`（原因：`{rec['refusal_reason']}`）"
                )
                if rec.get("gold_answer"):
                    lines.append(f"  - 标准答案：{rec['gold_answer']}")
                if rec["answer"]:
                    lines.append(f"  - 模型输出：{rec['answer'][:180]}")
                if judge.get("reason"):
                    lines.append(f"  - 裁判理由：{judge['reason']}")
        if found == 0:
            lines.append("- 本模式下未检测到上述典型失败案例。\n")
        lines.append("")

    out_path = results_dir / "failure_cases.md"
    out_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"[OK] 失败案例报告已导出至: {out_path}")


if __name__ == "__main__":
    main()
