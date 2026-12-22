import os,sys,hashlib,json,time,subprocess
from pathlib import Path
import numpy as np
sys.path.insert(0,"experiments")
from benchmark_b import evaluate,tokenizer
from src.ingestion import load_chunks
from src.retrieval import BM25Retriever, HybridRerankRetriever
worker="""
import sys,faiss,numpy as np
faiss.omp_set_num_threads(1)
x=np.load(sys.argv[1],allow_pickle=False)
idx=faiss.IndexFlatIP(1024)
idx.add(x)
print(idx.ntotal,flush=True)
while True:
    data=sys.stdin.buffer.read(4096)
    if not data: break
    q=np.frombuffer(data,dtype='float32').reshape(1,1024)
    scores,ids=idx.search(q,12)
    print(*ids[0],flush=True)
"""
p=Path('data/index/829db4814b69a8f211ac63521d3c88a1f1bf9633aad294b113745e31348ec519.npy')
y=np.load(p,allow_pickle=False)
assert y.shape==(551,1024)
proc=subprocess.Popen([sys.executable,'-B','-u','-c',worker,str(p)],stdin=subprocess.PIPE,stdout=subprocess.PIPE)
assert proc.stdout.readline().strip()==b'551'
class Index:
    def search(self,q,k):
        assert k==12
        proc.stdin.write(q.tobytes())
        proc.stdin.flush()
        ids=np.array([list(map(int,proc.stdout.readline().split()))])
        assert ids.shape==(1,k)
        return (y[ids[0]]@q.T).T,ids
from gpu_b import LaptopBGE,LaptopCE,check_gpu
import torch
check_gpu()
tokenizer._HAS_JIEBA=False
chunks=load_chunks(Path('data/processed/chunks.jsonl'))
qs=[json.loads(s) for s in Path('data/eval/b_evidence.jsonl').read_text(encoding='utf8').splitlines()]
hashes={c.chunk_id:hashlib.sha256(c.text.encode()).hexdigest() for c in chunks}
assert len(hashes)==551 and len(qs)==34 and all(hashes[q['chunk_id']]==q['sha256'] for q in qs)
lookup={c.chunk_id:i for i,c in enumerate(chunks)}
print('texts',hashlib.sha256(''.join(c.text for c in chunks).encode()).hexdigest())
print('ids',hashlib.sha256(''.join(lookup).encode()).hexdigest())
bm=BM25Retriever()
bm.build(chunks)
b=LaptopBGE('sentence_transformers',str(Path('hf/hub/models--BAAI--bge-m3/snapshots/5617a9f61b028005a4858fdac845db406aefb181')))
b.chunks=chunks
b._faiss_index=Index()
from ce_model import resolve_ce
ce=LaptopCE(resolve_ce())
for rep in range(2):
    print('ROUND',rep+1)
    for flag in (False,True):
        h=HybridRerankRetriever(bm,b,ce,12,60)
        h.expand=flag
        details=[]
        row=evaluate('BGE+RRF+CE'+('+QE' if flag else ''),h,qs,details)
        print('ROW',json.dumps(row),flush=True)
        print('DATA',json.dumps([[r['ms'],r['rank']]+[lookup[i] for i in r['hits']] for r in details]),flush=True)
    print('peak',torch.cuda.max_memory_allocated()/2**20)
proc.stdin.close()
proc.wait()
