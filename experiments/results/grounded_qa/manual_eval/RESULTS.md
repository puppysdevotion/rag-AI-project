# 40 道人工验收题评测

人工题使用同一版本的 17 份正式规章和 551 个切分片段。[人工验收题集](../../../../data/eval/manual_eval.jsonl)保存了原题措辞、题号、预期行为、标准答案和出处。20 道可回答题的标注证据已用原文逐一核对，另有 5 道需要追问适用条件、10 道领域内应拒题和 5 道领域外应拒题。本次沿用既有参数，将人工题留作独立验收。

## 检索对比

| 检索方案 | 文档 Recall@4 | 找齐标注证据 | 未找齐证据的题号 |
| --- | ---: | ---: | --- |
| BM25 | 100% | 18/20（90%） | m10、m11 |
| Dense | 100% | 14/20（70%） | m01、m03、m08、m10、m16、m18 |
| Hybrid+Rerank | 100% | 16/20（80%） | m01、m10、m11、m18 |

找齐证据要求目标文档的前四条召回结果共同覆盖该题全部标注片段。三种方案均命中目标文档，跨条款问题仍会漏掉部分依据。m10 同时询问学位复核的决定时限和送达时限，三种方案均未在前四条找齐对应证据。此前 45 题上 Hybrid+Rerank 的证据命中率为 96.67%，人工题显示多条件场景更难。 [检索明细](retrieval/summary.md)

系统采用 BM25、Top-4 和静态门槛 `0.18` 作为默认配置。人工题集上，该配置找齐 18/20 道可答题的标注证据，误拒 0/20 道可答题，放行 11/15 道明确应拒题及 4/5 道追问题。

## 生成前门控

下表固定 Hybrid+Rerank。误拒统计 20 道可答题，被放行的明确应拒题包含 10 道领域内题和 5 道领域外题。另有 5 道追问题应进入生成阶段，由模型指出缺少的适用条件。

| 策略 | 误拒可答题 | 放行应拒题 | 放行追问题 |
| --- | ---: | ---: | ---: |
| 当前静态 `0.22` | 0/20 | 12/15 | 4/5 |
| 静态对照 `0.35` | 2/20 | 8/15 | 3/5 |
| 现有分差方案，基础阈值 `0.35` | 3/20 | 8/15 | 3/5 |

当前静态门控放行了 10/10 道领域内应拒题和 2/5 道领域外应拒题。题目 m22 缺少入学年份等信息，当前门控提前拦截，模型失去了给出精准追问的机会。基础阈值均为 `0.35` 时，分差方案拦下的应拒题数与静态方案相同，但多误拒了 m04。现有配置继续使用静态门控。 [逐题门控和阈值曲线](gate/comparison.md)

## 真实模型验收状态

项目配置的模型服务在 `GET /v1/models` 返回响应前断开。本次评测覆盖检索和门控，模拟服务验证了各实验配置可以使用同一份人工题与检索证据。90% 的参考目标适用于真实输出。按 20 道可答题至少 18 道回答正确且引用支撑，15 道明确应拒题至少 14 道拒答准确验收。5 道追问题逐题核对是否问到关键缺项，按通过题数报告。

```powershell
python -B experiments/run_eval.py --dataset data/eval/manual_eval.jsonl --output-dir experiments/results/grounded_qa/manual_eval --retrieval-only
python -B experiments/run_grounded_qa_eval.py --dataset data/eval/manual_eval.jsonl --output-dir experiments/results/grounded_qa/manual_eval/gate
python -B experiments/run_eval.py --modes bm25 --dataset data/eval/manual_eval.jsonl --output-dir experiments/results/grounded_qa/manual_eval
python -B experiments/run_grounded_qa_eval.py --dataset data/eval/manual_eval.jsonl --output-dir experiments/results/grounded_qa/manual_eval/model --with-model
```
