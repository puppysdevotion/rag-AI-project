"""Verify every rank against the target ID, then export CSV and JSONL."""
import csv
import hashlib
import json
from pathlib import Path
from statistics import mean
import sys

def read(path):
    return [json.loads(s) for s in Path(path).read_text(encoding="utf8").splitlines()]

def verify(out):
    questions = read("data/eval/b_evidence.jsonl")
    chunks = read("data/processed/chunks.jsonl")
    lines = (out/"raw.txt").read_text(encoding="utf8").splitlines()
    for field, label in (("text","texts"), ("chunk_id","ids")):
        digest = hashlib.sha256("".join(c[field] for c in chunks).encode()).hexdigest()
        assert label+" "+digest in lines
    rows = [json.loads(s[4:]) for s in lines if s.startswith("ROW ")]
    data = [json.loads(s[5:]) for s in lines if s.startswith("DATA ")]
    assert len(rows)==len(data)==15 and len(questions)==34 and len(chunks)==551
    assert len(set(r["method"] for r in rows))==len(rows)
    cases = []
    for row, samples in zip(rows,data):
        assert len(samples)==34
        ranks=[]
        for question,(ms,rank,*indices) in zip(questions,samples):
            assert len(indices)==len(set(indices))<=5 and all(0<=i<len(chunks) for i in indices)
            ids = [chunks[i]["chunk_id"] for i in indices]
            gold = question["chunk_id"]
            assert rank==(ids.index(gold)+1 if gold in ids else 0)
            ranks.append(rank)
            cases.append(dict(method=row["method"],id=question["id"],question=question["question"],
                              ms=ms,rank=rank,gold=gold,hits=ids,first_text=chunks[indices[0]]["text"] if ids else ""))
        assert row["hit1"]==ranks.count(1) and row["hit5"]==sum(bool(r) for r in ranks)
        assert row["recall5"]==round(row["hit5"]/34,4)
        assert row["mrr5"]==round(mean(1/r if r else 0 for r in ranks),4)
        assert abs(row["mean_ms"]-mean(s[0] for s in samples))<0.0011
    with (out/"summary.csv").open("w",encoding="utf-8-sig",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (out/"cases.jsonl").write_text("".join(json.dumps(c,ensure_ascii=False)+"\n" for c in cases),encoding="utf8")
    print("Verified",len(cases),"cases")

if __name__=="__main__":
    verify(Path(sys.argv[1] if len(sys.argv)>1 else "results"))
