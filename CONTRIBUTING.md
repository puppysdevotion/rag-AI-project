# 团队协作与模块开发指南（CONTRIBUTING）

欢迎加入 **带证据引用与可信拒答的领域知识库问答系统** 项目组！
组长已将 **80+ 分标准的全流程基线（MVP + 三方案对比 + 两项消融 + Web演示）** 跑通并合入 `main` 分支。请各位成员按以下规范认领模块、并行迭代，向 **90+ 分** 冲刺。

---

## 一、 6 人分工与分支规划

| 成员 | 负责模块 | 专属 Git 分支名 | 允许修改的主要文件/目录 | 报告负责章节（`docs/REPORT_DRAFT.md`） |
| :--- | :--- | :--- | :--- | :--- |
| **成员 1（组长）** | 架构总控、配置、主干集成 | `main` | `configs/config.yaml`、`src/schemas.py`、`src/pipeline.py` | 第 1、2 章（问题定义与系统架构） |
| **成员 2** | 数据工程与切分优化 | `feat/member2-ingestion` | `data/raw/`、`src/ingestion/` | 第 3.1 节、第 4.1 节（数据来源、清洗与切分消融） |
| **成员 3** | 核心检索与重排序算法 | `feat/member3-retrieval` | `src/retrieval/`、`experiments/build_index.py` | 第 3.2 节、第 4.2 节（三种检索方案原理与对比） |
| **成员 4** | 证据引用与可信拒答机制 | `feat/member4-refusal` | `src/generation/` | 第 3.3 节、第 4.3 节（引用校验与双层拒答阈值消融） |
| **成员 5** | 评测体系与失败案例分析 | `feat/member5-eval` | `data/eval/`、`experiments/run_eval.py`、`experiments/analyze_cases.py` | 第 4、5、6 章（全指标汇总、失败案例分析与局限性） |
| **成员 6** | 可演示界面与工程交付 | `feat/member6-ui` | `app/`、`README.md`、答辩 PPT | 系统演示说明与复现手册 |

---

## 二、 协作红线（防合并冲突必读）

1. **禁止直接向 `main` 分支 `git push`**，所有修改必须先切出自己的专属分支，完成后提 Pull Request（PR）由组长 Review 合并。
2. **严禁擅自破坏 `src/schemas.py` 中的字段名**（`DocumentChunk`、`RetrievedChunk`、`CitationItem`、`QAResponse`）。如需新增字段，必须提供默认值以保证向后兼容。
3. **禁止在代码里硬编码本机绝对路径或 API Key**，所有路径与超参数统一放进 `configs/config.yaml`。
4. **每次提 PR 前必须通过本地自检**：
   ```powershell
   python experiments/build_index.py
   python experiments/run_ablation.py
   python experiments/run_eval.py --retrieval-only
   ```

---

## 三、 无 Tailscale 组员如何接入自己的 API（4 种方式任选）

仓库默认配置指向组长的 Tailscale 本地模型。**没有 Tailscale 的组员完全不需要改 `configs/config.yaml`**，任选以下一种方式即可 30 秒接入自己的 API（支持 DeepSeek、通义千问、硅基流动、本机 Ollama 等所有 OpenAI 兼容接口）：

### 方式 1（最推荐）：创建本地私有配置 `configs/config.local.yaml`
```powershell
copy configs\config.local.example.yaml configs\config.local.yaml
```
打开 `configs/config.local.yaml`，取消注释对应的平台并填入自己的 `api_key` 与 `model` 即可。
> 安全保障：`configs/config.local.yaml` 已写入 `.gitignore`，`git push` 时绝不会把你的个人 API Key 上传到 GitHub。

### 方式 2：通过环境变量临时覆盖
```powershell
$env:RAG_API_BASE_URL="https://api.deepseek.com/v1"
$env:RAG_API_KEY="sk-你的密钥"
$env:RAG_MODEL="deepseek-chat"
python experiments/run_eval.py
```

### 方式 3：在 Web 演示界面侧边栏直接填写
启动 `python -m streamlit run app/demo_streamlit.py` 后，展开左侧 **「🔌 自定义模型 API」** 面板填入即可实时切换。

### 方式 4：启动本地 HTTP REST API 服务（端口 `8000`）
```powershell
python app/api_server.py --host 0.0.0.0 --port 8000
```
提供 `GET /health` 与 `POST /api/ask` 接口，请求 JSON 中支持可选字段 `api_base_url`、`api_key`、`model` 动态指定任意 OpenAI 兼容模型接口。

---

## 四、 标准 Git 开发流程（新手可直接照抄）

```powershell
# 1. 克隆仓库到本地
git clone https://github.com/puppysdevotion/rag-AI-project.git
cd rag-AI-project

# 2. 切换到自己的开发分支（以成员3为例）
git checkout -b feat/member3-retrieval

# 3. 安装最小依赖并跑通基线确认环境正常
python -m pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
python experiments/build_index.py

# 4. 修改自己负责的模块代码与 docs/REPORT_DRAFT.md 对应章节...

# 5. 提交并推送到自己的远程分支
git add .
git commit -m "feat(retrieval): upgrade dense retriever to BGE + FAISS"
git push -u origin feat/member3-retrieval
```

推送后，在 GitHub 页面点击 **Compare & pull request**，在 PR 描述中贴出**修改前后的指标对比截图或表格**，@组长 审核合并。

---

## 四、 各成员 90+ 分冲刺创新点参考

- **成员 2（数据）**：补充真实高校 PDF 规章文档，增强 PDF 表格转 Markdown；实现 **Parent-Child（父子块）切分**（小块检索、大块生成）。
- **成员 3（检索）**：将 `config.yaml` 中 `dense.backend` 升级为 `sentence_transformers`（`BAAI/bge-small-zh-v1.5` / `bge-m3` + `FAISS`），`reranker.backend` 升级为 `cross_encoder`（`BAAI/bge-reranker-v2-m3`）；解决 `[q02]` 缩写词（“国奖” vs “国家奖学金”）和 `[q27]` 口语改写召回问题。
- **成员 4（拒答与引用）**：解决 `[q27]` 边界误拒（得分 0.2199 vs 阈值 0.22），探索**动态分差门控（Top1 - Top2 margin）**或**句级证据忠实度核查**。
- **成员 5（评测）**：将评测集扩充至 80~100 题；修复 LLM Judge 在推理模型下的 `max_tokens` 截断问题（`judge_parse_failed`），并抽检 20 题计算人工与 LLM 裁判的一致率。
- **成员 6（演示）**：在 `app/demo_streamlit.py` 实现引用编号 `[1]` 点击高亮原文、现场上传新 PDF 实时建库问答，以及录制答辩备份演示视频。
