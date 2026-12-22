"""Legacy question regression. Separate corpus, document-level labels."""
import json
import sys
import tempfile
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.ingestion import ingest_directory
from src.retrieval import tokenizer, BM25Retriever, DenseRetriever, HybridRerankRetriever, HeuristicReranker


def main():
    tokenizer._HAS_JIEBA = False
    with tempfile.TemporaryDirectory() as temp:
        chunks = ingest_directory(ROOT/"data/baseline_example", Path(temp)/"chunks.jsonl")
    qs = [json.loads(s) for s in (ROOT/"data/eval/qa_eval.jsonl").read_text(encoding="utf8").splitlines()]
    engine = HybridRerankRetriever(BM25Retriever(), DenseRetriever(), HeuristicReranker(False))
    engine.dense.cache_enabled = False
    engine.build(chunks)
    rows = []
    for q in qs:
        if not q["answerable"]:
            continue
        gold = set(q["gold_doc_ids"])
        if not gold or not gold <= {c.doc_id for c in chunks}:
            raise ValueError(q["id"])
        row = {"id":q["id"], "question":q["question"]}
        for flag, label in [(False,"base"), (True,"expanded")]:
            engine.expand = flag
            ids = [h.chunk.doc_id for h in engine.search(q["question"], 5)]
            row[label] = next((i for i, doc in enumerate(ids,1) if doc in gold), 0)
        rows.append(row)
    out = ROOT/"experiments/results/b_light"
    out.mkdir(parents=True, exist_ok=True)
    (out/"legacy.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf8")
    for key in ["base", "expanded"]:
        print(key, len(rows), "hit@1",sum(r[key]==1 for r in rows),"hit@5",sum(r[key]>0 for r in rows))
    print([r for r in rows if r["id"] in ("q02","q27") or r["base"]!=r["expanded"]])


if __name__ == "__main__":
    main()
