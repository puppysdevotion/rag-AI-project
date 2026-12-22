"""Local, content-addressed cache. No pickle or untrusted native index files."""
import hashlib
import json
import os
import tempfile
from pathlib import Path


def cache_path(retriever):
    root = Path(os.getenv("RAG_INDEX_DIR", Path(__file__).resolve().parents[2] / "data/index"))
    root.mkdir(parents=True, exist_ok=True)
    parts = ["v1", retriever.backend, retriever.model_name, os.getenv("RAG_MODEL_REV", ""),
             [(c.chunk_id, c.text) for c in retriever.chunks]]
    key = hashlib.sha256(json.dumps(parts, ensure_ascii=False).encode()).hexdigest()
    return root / (key + (".json" if retriever.backend == "tfidf_cosine" else ".npy"))


def save(path, obj):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
        try:
            if path.suffix == ".json":
                f.write(json.dumps(obj, ensure_ascii=False, separators=(",", ":")).encode())
            else:
                import numpy as np
                np.save(f, obj, allow_pickle=False)
            f.close()
            try:
                os.replace(tmp, path)
            except PermissionError:
                # Windows can lock the destination while another process reads it.
                # The built index is already available in memory.
                pass
        finally:
            f.close()
            tmp.unlink(missing_ok=True)


def load(path, count):
    try:
        if path.suffix == ".json":
            idf, vec, norms = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(idf, dict) and len(vec) == len(norms) == count:
                return idf, vec, norms
        else:
            import numpy as np
            arr = np.load(path, allow_pickle=False)
            if arr.ndim == 2 and arr.shape[0] == count and arr.dtype == np.float32 and np.isfinite(arr).all():
                return arr
    except (OSError, ValueError, EOFError, TypeError):
        pass
    return None
