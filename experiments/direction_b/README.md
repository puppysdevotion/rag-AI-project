# 方向 B｜组长交接说明

本目录是独立的方向 B 检索实验，基于 fbbb0f1。可整目录放入原仓库的 experiments/direction_b/，避免覆盖其他同学的文件。无需传入 API Key。原项目的 src/schemas.py 和 src/pipeline.py 保持不变。独立实验没有自动接管 Web 入口。

## 已完成的实验

- results 为报告所用首轮，repeat 为独立复跑。每轮的 raw.txt 是实测输出，DATA 每行按题序记录毫秒、目标排名和前五片段的零基序号，序号对应 data/processed/chunks.jsonl。summary.csv 为汇总，cases.jsonl 可核对问题和原文。排名 0 代表目标未进前五。运行 python verify.py 和 python verify.py repeat 可重算并检查全部记录，不需要 GPU。
- 设备为 RTX 5060 Laptop 8 GB、Windows、Python 3.11.9、torch 2.7.1+cu128、faiss-cpu 1.11.0、transformers 4.49.0。BGE-M3 版本锁定在 run_gpu.py。查询按每组预热一次后运行 34 题。timing 行依次为编码与建索引秒数、五次读取向量并重建索引毫秒数、最小对应内积和模型版本。peak 为 PyTorch 峰值分配 MiB。
- H 为启发式，E 为启发式加证据规则，QE 为查询扩展，Semantic 为 BGE-M3 正文窗口语义重排。轻量 RRF 采用 BM25 与 TF-IDF，深度 RRF 采用 BM25 与 BGE-M3。所有消融固定正则分词、候选深度 12、RRF 常数 60、最终返回 5。结果仅适用于随包开发集。
- 旧评测集 qa_eval.jsonl 配套 baseline_example，与当前 17 份制度不同。不要混用文档标签。

## 复现与合并

1. 首选在独立文件夹下使用 RUN_FIXED.bat。已有 B5060 环境时也可以将本包解压至新目录，再将原目录的 .venv 和 hf 留在原处，在原目录复制本包的 run_gpu.py、verify.py、reproduce.py、RUN_FIXED.bat 以及 ce_model.py 五个文件使用。不要继续使用旧 START.bat。新环境要求 Python 3.11 x64、NVIDIA 驱动及足够磁盘空间，首次联网下载依赖与权重。启动会自动建立 .venv。也可在已配好的环境中执行 python reproduce.py。结果输出至 runs 下独立时间目录并压缩。
2. 实验读取随包的 551 个片段，切分策略 section，长度 400，重叠 60。更换语料后须更新标注、重新建向量并修改固定规模检查。本实验对照仅限所附快照。原有 .npy 缓存与重编码逐行校验，错位会终止。若无缓存则本次编码后先保存。
3. GPU 主进程用 run_gpu.py 调用 experiments/gpu_b.py 与 src/retrieval；CPU 子进程仅加载 FAISS 与 NumPy，通过管道返回序号。请保留这个入口，不要用旧 experiments/benchmark_b.py --deep 同进程加载两个运行库。不要设置 KMP_DUPLICATE_LIB_OK。后者的 evaluate 函数仅用于复用评测口径。
4. 默认运行 15 组，含 CE（BGE-Reranker-v2-m3）及 CE+QE（先扩展再召回与重排）。若已有权重，请将环境变量 BGE_CE_DIR 指向含 config.json 与 model.safetensors 的目录，或放在本目录下的 models/BAAI_bge-reranker-v2-m3。否则程序从 Hugging Face 获取锁定版本，版本号和权重 SHA-256 见 ce_model.py。权重文件不随包分发。
   此次保留原 13 组两轮数据，使用相同设备、问题、向量与候选参数另跑两轮 CE。ce_raw.txt 为新增实测输出（本地路径已省略）。已有向量缓存和模型时，python ce_only.py 可单独复跑这两轮并打印明细。完整复现入口每次执行一轮。计时包含检索和重排，不含下载与首次加载。切勿将多轮结果解释成不同测试样本。
5. 合并主工程时可单独对照 src/retrieval 下的 dense.py、index_cache.py、hybrid.py、reranker.py、rewrite.py。默认 RAG_EVIDENCE 和 RAG_EXPAND 关闭。项目主流程原有深度入口没有实现此进程隔离，Windows 深度评测请用独立入口。实验依赖 requirements.txt 仅作用于本目录，切勿覆盖主工程依赖。

## 答辩要点

- 双路融合的价值在于互补。单独 BGE 首位命中 29 题，BM25 为 30 题，融合为 32 题。
- 在这套开发集上，启发式重排已达到首位全命中。正文窗口最高相似度会忽略上下文，B19 把工作站职责与专家组职责混淆。查询扩展也未带来额外收益。
- 34 题从原文反向设计，参与规则开发，两轮复测用于验证可重复性，不能视作 68 道独立测试。后续应由方向 D 独立出题，加入不可答样本。
