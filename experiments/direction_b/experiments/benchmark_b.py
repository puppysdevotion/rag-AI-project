"""Offline evidence retrieval evaluation on a pinned set of policy chunks."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import statistics
import sys
import tempfile
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.retrieval import tokenizer
from src.pipeline import DomainRAGPipeline
from src.retrieval import DenseRetriever, CrossEncoderReranker, HybridRerankRetriever, HeuristicReranker


def timed(fn, *args):
    start = perf_counter()
    value = fn(*args)
    return value, (perf_counter() - start) * 1000


def evaluate(name, engine, questions, details):
    print("评测", name, flush=True)
    engine.search(questions[0]["question"], 5)
    ranks, times = [], []
    for q in questions:
        hits, ms = timed(engine.search, q["question"], 5)
        ids = [h.chunk.chunk_id for h in hits]
        rank = ids.index(q["chunk_id"]) + 1 if q["chunk_id"] in ids else 0
        ranks.append(rank)
        times.append(ms)
        details.append(dict(method=name, id=q["id"], question=q["question"], rank=rank,
                            ms=round(ms, 3), gold=q["chunk_id"], hits=ids,
                            first_text=hits[0].chunk.text if hits else ""))
    return dict(method=name, hit1=ranks.count(1), hit5=sum(bool(r) for r in ranks),
                recall5=round(statistics.mean(bool(r) for r in ranks), 4),
                mrr5=round(statistics.mean(1/r if r else 0 for r in ranks), 4),
                mean_ms=round(statistics.mean(times), 3))


def benchmark_cache(dense, chunks, repeats):
    cold, warm = [], []
    for _ in range(repeats):
        with tempfile.TemporaryDirectory() as tmp:
            os.environ["RAG_INDEX_DIR"] = tmp
            dense.cache_enabled = True
            cold.append(timed(dense.build, chunks)[1])
            assert not dense.cache_hit
            warm.append(timed(dense.build, chunks)[1])
            assert dense.cache_hit
    return dict(backend=dense.backend, cold_ms=cold, warm_ms=warm,
                median_cold=statistics.median(cold), median_warm=statistics.median(warm))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--deep", action="store_true")
    parser.add_argument("--model", default="BAAI/bge-m3")
    parser.add_argument("--reranker", default="BAAI/bge-reranker-v2-m3")
    parser.add_argument("--jieba", action="store_true")
    args = parser.parse_args()
    if args.jieba and not tokenizer._HAS_JIEBA:
        parser.error("jieba not installed")
    tokenizer._HAS_JIEBA = args.jieba
    p = DomainRAGPipeline()
    dense = p.dense = DenseRetriever()
    p.build_knowledge_base(True)
    hashes = {c.chunk_id: hashlib.sha256(c.text.encode()).hexdigest() for c in p.chunks}
    qs = [json.loads(s) for s in (ROOT/"data/eval/b_evidence.jsonl").read_text(encoding="utf8").splitlines()]
    for q in qs:
        if hashes.get(q["chunk_id"]) != q["sha256"]:
            raise ValueError("知识库发生变化，请复核证据 " + q["id"])
    def hybrid(d, reranker, skip=False, expand=False):
        h = HybridRerankRetriever(p.bm25, d, reranker, 12, 60)
        h.skip_rerank, h.expand = skip, expand
        return h
    methods = {"BM25":p.bm25, "TFIDF":dense,
               "RRF":hybrid(dense, HeuristicReranker(False), True),
               "Hybrid":hybrid(dense, HeuristicReranker(False)),
               "Hybrid+QE":hybrid(dense, HeuristicReranker(False), expand=True),
               "Hybrid+Evidence":hybrid(dense, HeuristicReranker(True))}
    if args.deep:
        import faiss
        import torch, transformers
        from gpu_b import LaptopBGE, LaptopCE, check_gpu
        check_gpu()
        bge = LaptopBGE("sentence_transformers", args.model)
        bge.build(p.chunks)
        assert bge._faiss_index is not None
        ce = LaptopCE(args.reranker)
        methods.update({"BGE":bge, "BGE+RRF":hybrid(bge, ce, True),
                        "BGE+RRF+CE":hybrid(bge, ce), "BGE+RRF+CE+QE":hybrid(bge, ce, expand=True)})
    details = []
    rows = [evaluate(name, engine, qs, details) for name, engine in methods.items()]
    out = ROOT/"experiments/results"/("b_deep" if args.deep else "b_light")
    out.mkdir(parents=True, exist_ok=True)
    with (out/"summary.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    (out/"cases.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False)+"\n" for r in details), encoding="utf8")
    meta = dict(args=vars(args), chunks=len(hashes), questions=len(qs),
                bm25=[p.bm25.k1,p.bm25.b], python=sys.version, cache=benchmark_cache(dense,p.chunks,5))
    if args.deep:
        print("测量 BGE 向量持久化耗时")
        meta["deep_cache"] = benchmark_cache(bge,p.chunks,1)
        device = dict(gpu=torch.cuda.get_device_name(), torch=torch.__version__, cuda=torch.version.cuda,
                      faiss=faiss.__version__, transformers=transformers.__version__,
                      peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                      encoder_batch=4, rerank_batch=2, precision="fp16", max_length=512,
                      encoder_revision=bge._st_model.config._commit_hash,
                      reranker_revision=ce._model.config._commit_hash)
        (out/"device.json").write_text(json.dumps(device,indent=2),encoding="utf8")
    (out/"run.json").write_text(json.dumps(meta, indent=2), encoding="utf8")
    print((out/"summary.csv").read_text(encoding="utf-8-sig"))
    print(meta["cache"])


if __name__ == "__main__":
    main()
