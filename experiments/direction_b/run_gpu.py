import os,sys,json,time,subprocess,hashlib,statistics
from pathlib import Path
import numpy as np
sys.path.insert(0,'experiments')
from benchmark_b import evaluate,tokenizer
from src.ingestion import load_chunks
from src.retrieval import BM25Retriever, DenseRetriever, HybridRerankRetriever, HeuristicReranker
worker="""
import sys,numpy as np,faiss
faiss.omp_set_num_threads(1)
print(faiss.__version__,flush=True)
for line in iter(sys.stdin.buffer.readline,b''):
    if line.startswith(b'build'):
        n,d=map(int,line.split()[1:])
        x=np.frombuffer(sys.stdin.buffer.read(n*d*4),dtype='float32').reshape(n,d)
        index=faiss.IndexFlatIP(d)
        index.add(x)
        print(index.ntotal,flush=True)
    else:
        k=int(line)
        q=np.frombuffer(sys.stdin.buffer.read(d*4),dtype='float32').reshape(1,d)
        scores,ids=index.search(q,k)
        print(' '.join(map(str,ids[0])),flush=True)
"""
proc=subprocess.Popen([sys.executable,'-B','-u','-c',worker],stdin=subprocess.PIPE,stdout=subprocess.PIPE)
print('faiss',proc.stdout.readline())
def send(cmd,x):
    proc.stdin.write((cmd+'\n').encode())
    proc.stdin.write(x.tobytes())
    proc.stdin.flush()
    return proc.stdout.readline().decode().strip()
from gpu_b import LaptopBGE
import torch
tokenizer._HAS_JIEBA=False
chunks=load_chunks(Path('data/processed/chunks.jsonl'))
qs=[json.loads(s) for s in Path('data/eval/b_evidence.jsonl').read_text(encoding='utf8').splitlines()]
hashes={c.chunk_id:hashlib.sha256(c.text.encode()).hexdigest() for c in chunks}
assert len(hashes)==551 and len(qs)==34 and all(hashes[q['chunk_id']]==q['sha256'] for q in qs)
bm=BM25Retriever();bm.build(chunks)
tf=DenseRetriever();tf.cache_enabled=False;tf.build(chunks)
revision='5617a9f61b028005a4858fdac845db406aefb181'
path=Path("hf/hub/models--BAAI--bge-m3/snapshots")/revision
if not (path/"pytorch_model.bin").exists():
    from huggingface_hub import snapshot_download
    path=Path(snapshot_download("BAAI/bge-m3", revision=revision, cache_dir="hf/hub",
         allow_patterns=["config.json","tokenizer*.json","special_tokens_map.json","sentencepiece.bpe.model","pytorch_model.bin"]))
b=LaptopBGE('sentence_transformers',str(path))
b.chunks=chunks
b._encode_texts(['test'])
t=time.perf_counter()
x=b._encode_texts([c.text for c in chunks])
assert send('build 551 1024',x)=='551'
cold=time.perf_counter()-t
p=Path('data/index')/'829db4814b69a8f211ac63521d3c88a1f1bf9633aad294b113745e31348ec519.npy'
p.parent.mkdir(parents=True,exist_ok=True)
if not p.exists():
    np.save(p,x,allow_pickle=False)
warm=[]
for i in range(5):
    t=time.perf_counter()
    y=np.load(p,allow_pickle=False)
    assert send('build 551 1024',y)=='551'
    warm.append((time.perf_counter()-t)*1000)
print('timing',cold,warm,'mincos',np.min((x*y).sum(axis=1)),path.name)
assert np.min((x*y).sum(axis=1))>.999
class Index:
    def search(self,q,k):
        ids=np.array([list(map(int,send(str(k),q).split()))])
        assert ids.shape==(1,k)
        return (y[ids[0]]@q.T).T,ids
b._faiss_index=Index()
from src.schemas import RetrievedChunk
import re
def spans(text):
    text=re.sub(r'^\u3010[^\\n]*\u3011\\s*','',text).strip()
    return [text[i:i+128] for i in range(0,len(text),112)] or [' ']
parts=[spans(c.text) for c in chunks]
starts=np.cumsum([0]+list(map(len,parts)))
t=time.perf_counter()
passages=b._encode_texts([t for group in parts for t in group])
print('passages',len(passages),time.perf_counter()-t)
class Semantic:
    def rerank(self,query,candidates,top_k):
        vec=b._encode_texts([query])[0]
        rows=[]
        for cand in candidates:
            i=lookup[cand.chunk.chunk_id]
            relevance=float((passages[starts[i]:starts[i+1]]@vec).max())
            score=.65*relevance+.35*cand.norm_score
            rows.append(RetrievedChunk(cand.chunk,score,max(0.,min(1.,score)),'hybrid_rerank'))
        rows.sort(key=lambda r:-r.score)
        for i,r in enumerate(rows,1): r.rank=i
        return rows[:top_k]
def hybrid(d,skip=False,expand=False,ev=False):
    h=HybridRerankRetriever(bm,d,HeuristicReranker(ev))
    h.expand=expand
    h.skip_rerank=skip
    return h
methods={'BM25':bm,'TFIDF':tf,'RRF':hybrid(tf,True),'Hybrid':hybrid(tf),'Hybrid+QE':hybrid(tf,expand=True),'Hybrid+Evidence':hybrid(tf,ev=True),'BGE':b,'BGE+RRF':hybrid(b,True),'BGE+RRF+H':hybrid(b),'BGE+RRF+E':hybrid(b,ev=True),'BGE+RRF+E+QE':hybrid(b,expand=True,ev=True)}
for qe in (False,True):
    h=hybrid(b,expand=qe)
    h.reranker=Semantic()
    methods['BGE+RRF+Semantic'+('+QE' if qe else '')]=h
lookup={c.chunk_id:i for i,c in enumerate(chunks)}
print('texts',hashlib.sha256(''.join(c.text for c in chunks).encode()).hexdigest())
print('ids',hashlib.sha256(''.join(lookup).encode()).hexdigest())
for name,engine in methods.items():
    details=[]
    row=evaluate(name,engine,qs,details)
    print('ROW',json.dumps(row),flush=True)
    print('DATA',json.dumps([[r['ms'],r['rank']]+[lookup[i] for i in r['hits']] for r in details]),flush=True)
if "--ce" in sys.argv:
    from gpu_b import LaptopCE
    from ce_model import resolve_ce
    ce=LaptopCE(resolve_ce())
    for flag in (False,True):
        h=hybrid(b,expand=flag)
        h.reranker=ce
        details=[]
        row=evaluate("BGE+RRF+CE"+("+QE" if flag else ""),h,qs,details)
        print("ROW",json.dumps(row))
        print("DATA",json.dumps([[r["ms"],r["rank"]]+[lookup[i] for i in r["hits"]] for r in details]))
print('peak' ,torch.cuda.max_memory_allocated()/2**20)
proc.stdin.close()
proc.wait()
