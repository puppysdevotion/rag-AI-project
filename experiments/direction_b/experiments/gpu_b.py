import numpy as np
import torch
from transformers import AutoTokenizer, AutoModel, AutoModelForSequenceClassification
from src.retrieval import DenseRetriever, CrossEncoderReranker


def check_gpu():
    if not torch.cuda.is_available():
        raise RuntimeError("无法使用 CUDA，请检查 NVIDIA 驱动和 PyTorch 安装。")
    x = torch.ones((32,32), device="cuda", dtype=torch.float16)
    assert (x @ x)[0,0].item()==32
    print(torch.cuda.get_device_name(), "free GB", round(torch.cuda.mem_get_info()[0]/2**30,2))


def load(name, cls):
    print("正在下载或加载", name)
    tok = AutoTokenizer.from_pretrained(name, trust_remote_code=False)
    model = cls.from_pretrained(name, torch_dtype=torch.float16, trust_remote_code=False, use_safetensors=False if cls is AutoModel else None)
    return tok, model.eval().to("cuda")


class LaptopBGE(DenseRetriever):
    @torch.inference_mode()
    def _encode_texts(self, texts):
        if self._st_model is None:
            self.tok, self._st_model = load(self.model_name, AutoModel)
        vectors = []
        for i in range(0, len(texts), 4):
            if len(texts)>16 and i%80==0:
                print("编码片段", i, "/",len(texts))
            inp = self.tok(texts[i:i+4], padding=True, truncation=True,
                           max_length=512, return_tensors="pt").to("cuda")
            cls = self._st_model(**inp).last_hidden_state[:,0].float()
            vectors.append(torch.nn.functional.normalize(cls,dim=1).cpu().numpy())
        result = np.ascontiguousarray(np.concatenate(vectors),dtype="float32")
        if not np.isfinite(result).all():
            raise ValueError("模型产生非有限向量")
        return result


class LaptopCE(CrossEncoderReranker):
    def _get_model(self):
        if self._model is None:
            self.tok, self._model = load(self.model_name, AutoModelForSequenceClassification)
        return self

    @torch.inference_mode()
    def predict(self, pairs, activation_fn, batch_size):
        scores = []
        for i in range(0,len(pairs),2):
            batch = pairs[i:i+2]
            inp = self.tok([x for x,y in batch], [y for x,y in batch],
                           padding=True,truncation=True,max_length=512,return_tensors="pt").to("cuda")
            scores.extend(activation_fn(self._model(**inp).logits.float().flatten()).cpu().tolist())
        if len(scores)!=len(pairs) or not np.isfinite(scores).all():
            raise ValueError("重排器输出异常")
        return scores
