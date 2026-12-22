"""Streamlit 可演示 Web 界面（80分高起点初稿：单模式问答 + 三方案并排对比 + 实验结果看板）"""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config_loader import resolve_path
from src.generation.llm_client import LocalOpenAIClient
from src.pipeline import DomainRAGPipeline

st.set_page_config(
    page_title="带证据引用与可信拒答的领域知识库问答系统",
    page_icon="📚",
    layout="wide",
)


@st.cache_resource
def get_pipeline() -> DomainRAGPipeline:
    pipe = DomainRAGPipeline()
    pipe.build_knowledge_base(rebuild_chunks=True)
    return pipe


pipe = get_pipeline()

st.title("📚 带证据引用与可信拒答的领域知识库问答系统")
st.caption(
    f"领域：{pipe.config['project']['domain']} ｜ 知识库片段数：{len(pipe.chunks)} ｜ 本地模型接口：{pipe.config['generation']['base_url']}"
)

with st.sidebar:
    st.header("⚙️ 参数配置")
    top_k = st.slider("召回证据数量 (Top-K)", min_value=1, max_value=8, value=pipe.top_k)

    with st.expander("🔌 自定义模型 API", expanded=False):
        custom_base = st.text_input(
            "API Base URL",
            value=pipe.llm_client.base_url,
            help="支持 DeepSeek / 通义千问 / 硅基流动 / 本机 Ollama 等 OpenAI 兼容地址",
        )
        custom_key = st.text_input(
            "API Key",
            value=pipe.llm_client.api_key,
            type="password",
        )
        custom_model = st.text_input(
            "Model 名称",
            value=pipe.llm_client._configured_model,
            help="本地模型可填 auto，云端 API 请填具体模型名（如 deepseek-chat / qwen-plus）",
        )
        if st.button("应用 API 配置", use_container_width=True):
            new_client = LocalOpenAIClient(
                base_url=custom_base.strip(),
                api_key=custom_key.strip() or "EMPTY",
                model=custom_model.strip() or "auto",
                timeout_sec=pipe.llm_client.timeout_sec,
                bypass_proxy="auto",
            )
            pipe.llm_client = new_client
            pipe.generator.llm = new_client
            st.success("已切换当前会话模型接口！")

    st.divider()
    st.subheader("🧪 快捷测试样例")
    sample_questions = [
        "硕士研究生国家奖学金一年发多少钱？",
        "去欧美开国际顶会，学校专项资助最高能报销多少钱？",
        "没经过培训偷偷开机把贵重实验仪器弄坏了怎么赔偿？",
        "想换导师（转导）最多能换几次？快毕业了还能申请吗？",
        "（拒答-领域外）学校食堂二楼牛肉面多少钱一碗？",
        "（拒答-擦边球）文科类博士生毕业需要发表几篇 CSSCI 期刊论文？",
    ]
    for sq in sample_questions:
        clean_q = sq.split("）", 1)[-1] if "（拒答" in sq else sq
        if st.button(sq, use_container_width=True):
            st.session_state["prefill_question"] = clean_q

tab_qa, tab_compare, tab_eval = st.tabs(
    ["💬 智能问答与证据溯源", "⚖️ 三种检索方案同题对比", "📊 实验与消融结果看板"]
)

with tab_qa:
    modes = ["bm25", "dense", "hybrid_rerank"]
    mode = st.radio(
        "选择检索方案",
        options=modes,
        index=modes.index(pipe.default_mode),
        horizontal=True,
        format_func=lambda m: {
            "bm25": "方案 A：BM25 关键词检索",
            "dense": "方案 B：向量检索 (Dense)",
            "hybrid_rerank": "方案 C：混合检索 + 重排序",
        }[m],
    )
    question = st.text_input(
        "请输入您的问题：",
        value=st.session_state.get("prefill_question", ""),
        placeholder="例如：报销论文版面费需要准备哪些材料？",
    )

    if st.button("🚀 提交提问", type="primary") and question.strip():
        with st.spinner("正在检索证据并生成可信回答..."):
            resp = pipe.ask(question.strip(), retrieval_mode=mode, top_k=top_k)

        col_ans, col_ev = st.columns([3, 2], gap="large")
        with col_ans:
            st.subheader("回答结果")
            if resp.refused:
                st.warning(f"🛑 **触发可信拒答**（原因：`{resp.refusal_reason}`）")
                st.write(resp.answer)
                if resp.missing_info:
                    st.info(f"💡 **请补充信息**：{resp.missing_info}")
            else:
                st.success("✅ **已基于原始证据生成可追溯回答**")
                st.markdown(resp.answer)

            m1, m2, m3 = st.columns(3)
            m1.metric("总耗时", f"{resp.latency_ms.get('total_ms', 0):.0f} ms")
            m2.metric("检索耗时", f"{resp.latency_ms.get('retrieval_ms', 0):.1f} ms")
            m3.metric("生成耗时", f"{resp.latency_ms.get('generation_ms', 0):.0f} ms")

        with col_ev:
            st.subheader("📎 原始证据溯源")
            if resp.citations:
                for c in resp.citations:
                    with st.expander(
                        f"[{c.index}] {c.doc_name} · {c.section}（相关性 {c.norm_score:.2f}）",
                        expanded=True,
                    ):
                        st.caption(f"片段 ID: `{c.chunk_id}` ｜ {c.location or f'第 {c.page} 页'}")
                        if c.source_url.startswith(("https://", "http://")):
                            st.markdown(f"[查看原始文件](<{c.source_url}>)")
                        st.markdown(c.snippet)
            else:
                st.caption("本次无正式引用片段，以下为初筛候选片段供核查拒答依据：")
                for r in resp.retrieved_chunks:
                    with st.expander(
                        f"Rank {r.rank} | {r.chunk.doc_name}（归一化分 {r.norm_score:.2f}）"
                    ):
                        st.markdown(r.chunk.text)

with tab_compare:
    st.caption("输入同一个问题，现场并排展示 BM25 / Dense / Hybrid+Rerank 三种方案的回答、引用与耗时差异。")
    cmp_q = st.text_input(
        "输入对比测试问题：",
        value=st.session_state.get("prefill_question", "没经过培训偷偷开机把贵重实验仪器弄坏了怎么赔偿？"),
        key="cmp_input",
    )
    if st.button("⚡ 运行三方案并排对比", type="primary") and cmp_q.strip():
        cols = st.columns(3)
        mode_labels = [
            ("bm25", "方案 A：BM25"),
            ("dense", "方案 B：Dense"),
            ("hybrid_rerank", "方案 C：Hybrid + Rerank"),
        ]
        for col, (m_key, m_title) in zip(cols, mode_labels):
            with col:
                st.subheader(m_title)
                with st.spinner(f"运行 {m_key}..."):
                    r = pipe.ask(cmp_q.strip(), retrieval_mode=m_key, top_k=top_k)
                if r.refused:
                    st.warning(f"🛑 拒答（`{r.refusal_reason}`）")
                else:
                    st.success(f"✅ 有据回答（引用 {len(r.citations)} 条）")
                st.write(r.answer)
                top_s = max((x.norm_score for x in r.retrieved_chunks), default=0.0)
                st.caption(
                    f"最高检索分：{top_s:.2f} ｜ 总耗时：{r.latency_ms.get('total_ms', 0):.0f} ms"
                )
                if r.citations:
                    st.caption("引用来源：" + "；".join(f"[{c.index}]{c.doc_name}" for c in r.citations))

with tab_eval:
    results_dir = resolve_path(pipe.config["paths"]["results_dir"])
    summary_file = results_dir / "summary.md"
    if not summary_file.exists():
        summary_file = results_dir / "retrieval" / "summary.md"
    ablation_file = results_dir / "ablation_summary.md"
    failure_file = results_dir / "failure_cases.md"

    if summary_file.exists():
        st.markdown(summary_file.read_text(encoding="utf-8"))
    else:
        st.info("尚未检测到对比实验结果，请先在终端运行 `python experiments/run_eval.py`。")

    st.divider()
    if ablation_file.exists():
        st.markdown(ablation_file.read_text(encoding="utf-8"))
    else:
        st.info("尚未检测到消融实验结果，请先在终端运行 `python experiments/run_ablation.py`。")

    st.divider()
    if failure_file.exists():
        with st.expander("🔍 查看自动导出的典型失败案例", expanded=False):
            st.markdown(failure_file.read_text(encoding="utf-8"))
