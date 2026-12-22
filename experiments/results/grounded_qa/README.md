# 证据引用与可信拒答评测

评测使用项目中的 17 份正式规章和 551 个证据块。[正式评测集](../../../data/eval/policy_eval.jsonl) 包含 30 道可回答题、10 道领域内证据不足题和 5 道领域外题。每道可答题标注目标文档和原文证据。[示例评测集](../../../data/eval/qa_eval.jsonl) 用于复核历史数据。

系统默认采用 BM25、Top-4 和静态门槛 `0.18`。在正则分词环境中，BM25 在正式评测集上找齐了 30/30 道可回答题的证据，在人工题集上找齐了 18/20 道。

- [团队报告](../../../docs/REPORT_DRAFT.md) 说明了证据引用、可信拒答和相应的实验结果。
- [45 题检索结果](policy_eval/retrieval/summary.md) 比较 BM25、Dense 和 Hybrid+Rerank。运行下方复现命令会生成完整逐题记录 `eval_details.json`。
- [45 题阈值与切分消融](policy_eval/ablation_summary.md) 记录同一套正式题上的两个对照实验。
- [18 道陷阱题对比](trap_eval/comparison.md) 包含门控阈值扫描、逐题决定和 [权衡曲线](trap_eval/threshold_tradeoff.svg)。题集与 45 道正式评测题分开维护。
- [40 道人工验收题结果](manual_eval/RESULTS.md) 包含三路检索比较、追问题处理和固定参数下的门控对比。[评测题集](../../../data/eval/manual_eval.jsonl)

## 本地复现

```powershell
python -B experiments/run_eval.py --retrieval-only
python -B experiments/run_ablation.py
python -B experiments/run_grounded_qa_eval.py
```

## 真实模型测试

在项目已有的 `configs/config.local.yaml` 中配置可访问的 OpenAI 兼容接口，也可以使用 `RAG_API_BASE_URL`、`RAG_API_KEY` 和 `RAG_MODEL`。可用配置模板见 [config.local.example.yaml](../../../configs/config.local.example.yaml)。当前仓库默认接口的 `GET /v1/models` 请求在返回响应前断开连接，阶段实验使用本地检索。

模型服务可用后，`python -B experiments/run_grounded_qa_eval.py --with-model` 使用同一批问题、检索证据和模型，对照基线实现（提交 `261189f`）与当前实现的两种门控策略。脚本通过 Chat Completions 接口调用模型，记录答案、引用、拒答原因、追问信息和生成耗时。45 题端到端结果可通过 `python -B experiments/run_eval.py` 写入 `policy_eval/`，本地检索结果保存在 `policy_eval/retrieval/`。

默认配置可用 `python -B experiments/run_eval.py --modes bm25 --dataset data/eval/manual_eval.jsonl --output-dir experiments/results/grounded_qa/manual_eval` 验收。可答题的目标为至少 18/20 道答案正确且引用支撑，明确应拒题至少 14/15 道处理正确。5 道追问题按实际问到的关键条件逐题核对。
