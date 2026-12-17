# 带证据引用与可信拒答的领域知识库问答系统（Domain RAG QA）

本项目为课程设计**工程题目 1** 的 **80 分标准高起点初稿**，全流程已对接 Tailscale 本地大模型接口（`http://100.66.152.126:8888/v1`），内置 8 份高校研究生培养与管理规章制度、45 条分级评测集（含 30 条可回答 + 15 条领域外/擦边球拒答题）、三种检索方案对比脚本、LLM-as-a-Judge 全指标评测、两项消融实验脚本与三标签页 Streamlit 演示系统。

---

## 1. 无 Tailscale 组员如何用自己的 API 完成复现

仓库默认配置指向组长的 Tailscale 本地模型。**没有 Tailscale 的组员无需改动 `configs/config.yaml`**，只需在运行任何复现脚本前，任选以下一种方式接入自己的 OpenAI 兼容 API（支持 **DeepSeek / 通义千问 / 硅基流动 / 本机 Ollama**）：

- **方式 A（推荐，一次配置永久生效）**：复制本地私有模板并填入自己的 Key（该文件已在 `.gitignore` 中，不会上传泄露密钥）：
  ```powershell
  copy configs\config.local.example.yaml configs\config.local.yaml
  # 打开 configs/config.local.yaml，取消对应平台注释并填入 api_key 与 model
  ```
- **方式 B（环境变量临时覆盖）**：
  ```powershell
  $env:RAG_API_BASE_URL="https://api.deepseek.com/v1"
  $env:RAG_API_KEY="sk-你的密钥"
  $env:RAG_MODEL="deepseek-chat"
  ```
- **方式 C（Web 界面或 HTTP API 动态传入）**：
  - Web 界面：启动 Streamlit 后在左侧「🔌 自定义模型 API」折叠栏填入即可实时切换；
  - HTTP API：启动 `python app/api_server.py --port 8000` 后，可在 `POST /api/ask` 请求体中直接传 `api_base_url`、`api_key`、`model`。

> 详细分工、Git 分支规范与 PR 提交流程请见 [CONTRIBUTING.md](CONTRIBUTING.md)；项目报告初稿请见 [docs/REPORT_DRAFT.md](docs/REPORT_DRAFT.md)。

---

## 2. 快速复现全流程

```powershell
cd rag-AI-project
python -m pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple

# 1) 离线文档切分 + 建库 + 模型 API 连通性自检
python experiments/build_index.py

# 2) 运行必做三方案全指标对比实验（含 LLM-as-a-Judge 问答正确率与幻觉率）
python experiments/run_eval.py
# 若只想快速调试检索或跳过 Judge，可用：
# python experiments/run_eval.py --no-judge
# python experiments/run_eval.py --retrieval-only

# 3) 运行两项消融实验（拒答阈值消融 + Chunk 切分粒度消融）
python experiments/run_ablation.py

# 4) 自动导出典型失败案例素材
python experiments/analyze_cases.py

# 5) 启动三标签页可演示 Web 界面（含单模式问答 / 三方案并排对比 / 实验看板）
python -m streamlit run app/demo_streamlit.py

# 6) （可选）启动本地 HTTP REST API 服务（默认端口 8000，提供 GET /health 与 POST /api/ask）
python app/api_server.py --host 0.0.0.0 --port 8000
```

---

## 3. 工程结构与 6 人分工 / 创新点提炼指南

组长已将全流程打通并达到课程设计 80 分基准线。其余 5 位组员可在保持 [schemas.py](src/schemas.py) 接口不变的前提下，各自负责对应模块并提炼 **90+ 分冲刺创新点**：

| 成员 | 负责目录 / 文件 | 当前 80 分基线 | 推荐进阶创新点（答辩加分项） |
| :--- | :--- | :--- | :--- |
| **成员 1（组长）** | `configs/`、`src/schemas.py`、`src/pipeline.py` | 全流程打通、配置化管理、接口契约锁死 | 统筹主干集成、全链路异常降级与延迟优化、撰写系统总体架构 |
| **成员 2（数据与切分）** | `data/raw/`、`src/ingestion/` | 8 份 Markdown 规章 + 标题段落感知切分 | 接入真实 PDF 表格无损转 Markdown；实现 **Parent-Child（父子块）切分**，用小块精准检索、大块完整送入 LLM |
| **成员 3（检索与重排）** | `src/retrieval/`、`experiments/build_index.py` | BM25 + 轻量向量 + RRF + 启发式重排 | 切换 `config.yaml` 接入真实 **BGE-M3 + FAISS + BGE-Reranker-v2-m3**；增加 **Query Rewriting（查询改写/同义扩展）** 提升口语题召回 |
| **成员 4（引用与拒答）** | `src/generation/` | 行内 `[n]` 引用校验 + 静态阈值双层拒答 | 实现 **动态分差门控**（结合 Top1 分数与 Top1-Top2 置信度边际）；引入**句级证据核查**进一步压低幻觉率 |
| **成员 5（评测与分析）** | `data/eval/`、`experiments/` | 45 题评测集 + LLM-as-a-Judge + 2 项消融 | 扩充至 80~100 题并做**人工抽检 vs LLM裁判一致性校准（Kappa/一致率）**；绘制 PR/阈值权衡曲线与系统性错误分类 |
| **成员 6（演示与交付）** | `app/`、`README.md`、答辩 PPT | Streamlit 三标签页演示（含并排对比与看板） | 实现**答案中 `[n]` 点击高亮对应原文片段**、支持用户现场上传新 PDF 实时入库问答、补充多轮追问上下文 |
