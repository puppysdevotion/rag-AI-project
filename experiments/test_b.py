import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.retrieval import DenseRetriever
from src.schemas import DocumentChunk
from src.retrieval.rewrite import expand_query, evidence_score


class Tests(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.dir = Path(d.name)
        env = patch.dict(os.environ, RAG_INDEX_DIR=d.name, RAG_CACHE="1")
        env.start()
        self.addCleanup(env.stop)
        self.chunks = [DocumentChunk(str(i),"d","doc","s",1,s) for i,s in enumerate(["国家奖学金","研究生休学"])]

    def test_alias(self):
        self.assertEqual(expand_query("国奖"), "国奖 国家奖学金")
        self.assertEqual(expand_query("国家奖学金"),"国家奖学金")

    def test_heading(self):
        self.assertLess(evidence_score("要求","【标题】\n第二章 组建",.6), .6)
        self.assertEqual(evidence_score("要求","第九条 组建。",.6), .6)

    def test_cache(self):
        a = DenseRetriever()
        a.build(self.chunks)
        b = DenseRetriever()
        b.build(self.chunks)
        self.assertTrue(b.cache_hit)
        self.assertEqual(a.search("休学"), b.search("休学"))
        next(self.dir.glob("*.json")).write_bytes(b"{")
        b.build(self.chunks)
        self.assertFalse(b.cache_hit)
        b.build(self.chunks[::-1])
        self.assertFalse(b.cache_hit)
        self.chunks[0].text = "内容变更"
        b.build(self.chunks)
        self.assertFalse(b.cache_hit)
        self.assertEqual(b.search(" "), [])

    def test_cache_publish_lock_does_not_stop_retrieval(self):
        a = DenseRetriever()
        with patch("src.retrieval.index_cache.os.replace", side_effect=PermissionError):
            a.build(self.chunks)
        self.assertEqual(a.search("休学")[0].chunk.chunk_id, "1")
        self.assertEqual(list(self.dir.iterdir()), [])

    def test_vector_cache_mock(self):
        import numpy as np
        a = DenseRetriever("sentence_transformers")
        with patch.object(a, "_encode_texts", return_value=np.eye(2, dtype=np.float32)) as encode:
            a.build(self.chunks)
            a.build(self.chunks)
            self.assertEqual(encode.call_count, 1)
            self.assertTrue(a.cache_hit)


if __name__ == "__main__":
    unittest.main()
