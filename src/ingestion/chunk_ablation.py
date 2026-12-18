"""Run from the repository root: python -m src.ingestion.chunk_ablation"""
import csv
from pathlib import Path
import matplotlib.pyplot as plt
from src.ingestion.loader import chunk_document
from src.retrieval.bm25 import BM25Retriever

# Question, official source identifier and literal answer-bearing evidence.
PROBES = [
    ("今年国奖工业软件研究所的等额和差额指标各有几个？", "42244", "工业软件研究所 | 3 | 2"),
    ("卫星互联网研究所的国奖差额推荐名额是多少？", "42244", "卫星互联网研究所 | 3 | 2"),
    ("2026年社会奖学金列出的人工智能专业代码是多少？", "43624", "人工智能 | 85410"),
    ("同一年能领几次社会奖助学金？", "43624", "一次社会奖助学金"),
    ("2026年秋季学业奖学金老生二等奖的金额和覆盖率是多少？", "43044", "二等 | 4000元 | 40%"),
    ("新生特等学业奖学金的金额和名额怎么算？", "43044", "特等 | 10000元 | 推免生人数"),
    ("因病休学以后申请复学还需提供什么材料？", "4712", "诊断证明"),
    ("新生保留入学资格期满什么时候申请入学？", "4712", "应入学学年开学一周内"),
    ("阻碍学校管理人员依法执行公务会受到什么处分？", "4713", "视情节给予警告以上处分"),
    ("科研协作项目分成哪两类？", "25894", "“合作外拨”项目和“外部协作”项目"),
    ("外部协作项目验收时还要提交哪张登记表？", "25894", "科研协作项目验收登记表"),
    ("省部级科研平台可以设几名副主任？", "25874", "副主任1名"),
    ("联合创新中心的配套保障如何核算？", "25914", "实际到款等业绩进行核算"),
    ("院士工作站项目中期交流由谁汇报？", "25924", "各项目负责人或主要参与人须汇报"),
    ("谁负责组织共享仪器采购的可行性和技术参数论证？", "4488", "共享中心组织可行性及技术参数论证"),
    ("学位授予复核办法适用于哪些人？", "xiandianzikejidaxueyanjiushengxueweishouyufuhegongzuozanxingbanfa", "申请或取得硕士、博士学位的人员"),
]


def main():
    # Pin the repository character tokenizer for cross-machine comparability.
    from src.retrieval import tokenizer
    tokenizer._HAS_JIEBA = False
    out = Path("experiments/results/ingestion")
    out.mkdir(exist_ok=True, parents=True)
    summaries, details = [], []
    for strategy, size in [("fixed", 400), ("section", 200), ("section", 400), ("section", 600)]:
        chunks = [c for path in sorted(Path("data/raw").glob("*.md"))
                  for c in chunk_document(path, size, 60, strategy)]
        bm = BM25Retriever()
        bm.build(chunks)
        ranks = []
        for question, source, evidence in PROBES:
            def matches(chunk):
                return Path(chunk.metadata["source_filename"]).stem == source and evidence in chunk.text
            hits = bm.search(question, top_k=4)
            rank = next((i for i, hit in enumerate(hits, 1) if matches(hit.chunk)), 0)
            ranks.append(rank)
            details.append([strategy, size, question, source, evidence, rank, hits[0].chunk.chunk_id])
        n = len(ranks)
        summaries.append([strategy, size, len(chunks), sum(bool(r) for r in ranks)/n,
                          sum(1/r for r in ranks if r)/n])
    for file, headers, rows in [
        ("summary", ["strategy","size","chunks","Recall@4","MRR@4"], summaries),
        ("details", ["strategy","size","question","source","evidence","rank","top1_chunk"], details)]:
        with (out / (file + ".csv")).open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(headers)
            writer.writerows(rows)
    fig, ax = plt.subplots(figsize=(7, 3.8))
    for i, metric in enumerate(["Recall@4", "MRR@4"]):
        ax.bar([j + (i-.5)*.36 for j in range(4)], [r[3+i] for r in summaries], .36, label=metric)
    ax.set_xticks(range(4), [f"{r[0]}-{r[1]}" for r in summaries])
    ax.set_ylim(0, 1.13)
    ax.legend(ncol=2)
    ax.set_ylabel("Evidence retrieval score")
    fig.tight_layout()
    fig.savefig(out / "chunk_sizes.png", dpi=300)
    print(summaries)


if __name__ == "__main__":
    main()

