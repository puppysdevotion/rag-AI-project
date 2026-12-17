"""方案 B：向量检索（支持零依赖 TF-IDF 余弦 MVP、本地 SentenceTransformers/FAISS、OpenAI 兼容 Embedding API）"""

from __future__ import annotations

import json
import math
import re
import urllib.request
from collections import Counter
from typing import Dict, List, Optional

from src.retrieval.base import BaseRetriever
from src.schemas import DocumentChunk, RetrievedChunk


def _char_ngrams(text: str) -> List[str]:
    clean = re.sub(r"\s+", "", text.lower())
    grams: List[str] = []
    # 英文/数字词 + 中文 2-gram / 3-gram，具备较强的语义近似与子串容错能力
    grams.extend(re.findall(r"[a-z0-9]+", clean))
    cn = "".join(re.findall(r"[\u4e00-\u9fff]+", clean))
    for n in (2, 3):
        for i in range(max(0, len(cn) - n + 1)):
            grams.append(cn[i : i + n])
    if not grams:
        grams = list(clean)
    return grams


class DenseRetriever(BaseRetriever):
    name = "dense"

    def __init__(
        self,
        backend: str = "tfidf_cosine",
        model_name: str = "BAAI/bge-small-zh-v1.5",
        api_base_url: str = "",
        api_key: str = "EMPTY",
    ) -> None:
        self.backend = backend
        self.model_name = model_name
        self.api_base_url = api_base_url.rstrip("/")
        self.api_key = api_key

        self.chunks: List[DocumentChunk] = []
        # tfidf_cosine 状态
        self._idf: Dict[str, float] = {}
        self._doc_vecs: List[Dict[str, float]] = []
        self._doc_norms: List[float] = []
        # dense embedding 状态
        self._st_model = None
        self._embeddings = None  # numpy ndarray (N, D)
        self._faiss_index = None

    def _encode_texts(self, texts: List[str]):
        import numpy as np

        if self.backend == "sentence_transformers":
            if self._st_model is None:
                from sentence_transformers import SentenceTransformer

                self._st_model = SentenceTransformer(self.model_name)
            vecs = self._st_model.encode(texts, normalize_embeddings=True)
            return np.asarray(vecs, dtype="float32")

        if self.backend == "openai_api":
            url = f"{self.api_base_url}/embeddings"
            payload = json.dumps(
                {"model": self.model_name, "input": texts}
            ).encode("utf-8")
            req = urllib.request.Request(
                url,
                data=payload,
                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {self.api_key}",
                },
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=60) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            embs = [item["embedding"] for item in data["data"]]
            arr = np.asarray(embs, dtype="float32")
            norms = np.linalg.norm(arr, axis=1, keepdims=True) + 1e-12
            return arr / norms

        raise ValueError(f"Unsupported dense backend: {self.backend}")

    def build(self, chunks: List[DocumentChunk]) -> None:
        self.chunks = list(chunks)
        if not self.chunks:
            return

        if self.backend == "tfidf_cosine":
            df: Counter[str] = Counter()
            raw_tfs: List[Counter[str]] = []
            for ch in self.chunks:
                tf = Counter(_char_ngrams(ch.text))
                raw_tfs.append(tf)
                for g in tf.keys():
                    df[g] += 1
            n = len(self.chunks)
            self._idf = {
                g: math.log((n + 1.0) / (c + 1.0)) + 1.0 for g, c in df.items()
            }
            self._doc_vecs = []
            self._doc_norms = []
            for tf in raw_tfs:
                vec = {g: (1.0 + math.log(cnt)) * self._idf[g] for g, cnt in tf.items()}
                norm = math.sqrt(sum(v * v for v in vec.values())) or 1e-12
                self._doc_vecs.append(vec)
                self._doc_norms.append(norm)
            return

        # sentence_transformers / openai_api
        texts = [c.text for c in self.chunks]
        self._embeddings = self._encode_texts(texts)
        try:
            import faiss

            dim = self._embeddings.shape[1]
            index = faiss.IndexFlatIP(dim)
            index.add(self._embeddings)
            self._faiss_index = index
        except ImportError:
            self._faiss_index = None

    def _search_tfidf(self, query: str, top_k: int) -> List[RetrievedChunk]:
        q_tf = Counter(_char_ngrams(query))
        q_vec = {
            g: (1.0 + math.log(cnt)) * self._idf[g]
            for g, cnt in q_tf.items()
            if g in self._idf
        }
        q_norm = math.sqrt(sum(v * v for v in q_vec.values()))
        if q_norm == 0:
            return []

        scored = []
        for idx, d_vec in enumerate(self._doc_vecs):
            dot = sum(v * d_vec[g] for g, v in q_vec.items() if g in d_vec)
            if dot > 0:
                cos = dot / (q_norm * self._doc_norms[idx])
                # 将余弦相似度平缓放大到便于门控的 [0, 1] 区间
                norm_score = min(1.0, cos * 2.2)
                scored.append((cos, norm_score, idx))

        scored.sort(key=lambda x: x[0], reverse=True)
        return [
            RetrievedChunk(
                chunk=self.chunks[idx],
                score=cos,
                norm_score=norm_score,
                source=self.name,
                rank=rank,
            )
            for rank, (cos, norm_score, idx) in enumerate(scored[:top_k], start=1)
        ]

    def search(self, query: str, top_k: int = 5) -> List[RetrievedChunk]:
        if not self.chunks:
            return []
        if self.backend == "tfidf_cosine":
            return self._search_tfidf(query, top_k)

        import numpy as np

        q_emb = self._encode_texts([query])
        if self._faiss_index is not None:
            scores, indices = self._faiss_index.search(
                q_emb, min(top_k, len(self.chunks))
            )
            pairs = list(zip(scores[0].tolist(), indices[0].tolist()))
        else:
            sims = np.dot(self._embeddings, q_emb[0])
            top_idx = np.argsort(-sims)[:top_k]
            pairs = [(float(sims[i]), int(i)) for i in top_idx]

        results: List[RetrievedChunk] = []
        for rank, (sim, idx) in enumerate(pairs, start=1):
            if idx < 0:
                continue
            norm_score = max(0.0, min(1.0, (sim + 1.0) / 2.0 if sim < 0 else sim))
            results.append(
                RetrievedChunk(
                    chunk=self.chunks[idx],
                    score=sim,
                    norm_score=norm_score,
                    source=self.name,
                    rank=rank,
                )
            )
        return results
