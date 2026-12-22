import os
from pathlib import Path
import hashlib

REV = '953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e'
SHA = 'd9e3e081faff1eefb84019509b2f5558fd74c1a05a2c7db22f74174fcedb5286'

def resolve_ce():
    folder = Path(os.getenv('BGE_CE_DIR', 'models/BAAI_bge-reranker-v2-m3'))
    if not folder.is_dir():
        from huggingface_hub import snapshot_download
        folder = Path(snapshot_download('BAAI/bge-reranker-v2-m3', revision=REV,
            cache_dir='hf/hub',allow_patterns=['config.json','tokenizer*.json','special_tokens_map.json','sentencepiece.bpe.model','model.safetensors']))
    with (folder/'model.safetensors').open('rb') as f:
        if hashlib.file_digest(f,'sha256').hexdigest()!=SHA:
            raise ValueError('Unexpected CE model weights. Check BGE_CE_DIR.')
    return str(folder)
