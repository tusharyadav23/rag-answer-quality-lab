"""Download, verify and run the three small models. Everything runs on a CPU.

Each file has a primary source (Hugging Face or PyPI) and, where one exists, an
npm mirror holding the same bytes, for networks that block Hugging Face. Both
are checked against the same SHA-256, so it doesn't matter which one answers.
"""
import hashlib
import io
import json
import os
import tarfile
import urllib.request
import zipfile
from pathlib import Path

import numpy as np

CACHE = Path(os.environ.get("RAGLAB_CACHE", Path(__file__).resolve().parent.parent / ".cache"))
HF = "https://huggingface.co"
NPM = "https://registry.npmjs.org"
MINILM = f"{HF}/sentence-transformers/all-MiniLM-L6-v2/resolve/c9745ed1d9f207416be6d2e6f8de32d1f16199bf"
MSMARCO = f"{HF}/Xenova/ms-marco-MiniLM-L-6-v2/resolve/a09144355adeed5f58c8ed011d209bf8ee5a1fec"
NPM_MINILM = f"{NPM}/@xcidos/genesis-memory-model/-/genesis-memory-model-0.1.0-alpha.1.tgz"
NPM_MSMARCO = f"{NPM}/kontexta-reranker-model/-/kontexta-reranker-model-1.1.0.tgz"
IN_NPM = "package/models/Xenova/ms-marco-MiniLM-L-6-v2"

# name: (sha256, [(url, path inside the archive or None), ...])
FILES = {
    "embedder.onnx": (
        "6fd5d72fe4589f189f8ebc006442dbb529bb7ce38f8082112682524616046452",
        [(f"{MINILM}/onnx/model.onnx", None), (NPM_MINILM, "package/onnx/model.onnx")]),
    "embedder-tokenizer.json": (
        "be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037",
        [(f"{MINILM}/tokenizer.json", None), (NPM_MINILM, "package/tokenizer.json")]),
    "reranker.onnx": (
        "c623d0bcb99f4622beb413eaef00cfbe5db20df9f1dd982da4b4f26022881870",
        [(f"{MSMARCO}/onnx/model.onnx", None), (NPM_MSMARCO, f"{IN_NPM}/onnx/model.onnx")]),
    "reranker-tokenizer.json": (
        "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66",
        [(f"{MSMARCO}/tokenizer.json", None), (NPM_MSMARCO, f"{IN_NPM}/tokenizer.json")]),
    "smollm2.gguf": (
        "b179c9523d0e6a0f98a330c7562b682750a6f8c8c15e5bc70ea373728110db53",
        [("pypi:llm-smollm2/0.1.2", "llm_smollm2/SmolLM2-135M-Instruct.Q4_1.gguf")]),
}


def _download(url: str) -> bytes:
    if url.startswith("pypi:"):
        with urllib.request.urlopen(f"https://pypi.org/pypi/{url[5:]}/json", timeout=60) as r:
            files = json.load(r)["urls"]
        url = next(f["url"] for f in files if f["filename"].endswith(".whl"))
    with urllib.request.urlopen(url, timeout=300) as r:
        return r.read()


def fetch(name: str) -> Path:
    """Return the local path of a model file, downloading it on first use."""
    path = CACHE / name
    if path.exists():
        return path
    sha, sources = FILES[name]
    CACHE.mkdir(parents=True, exist_ok=True)
    errors = []
    for url, member in sources:
        try:
            print(f"Downloading {name} from {url.split('/resolve')[0]}", flush=True)
            data = _download(url)
            if member and url.startswith("pypi:"):
                data = zipfile.ZipFile(io.BytesIO(data)).read(member)
            elif member:
                data = tarfile.open(fileobj=io.BytesIO(data)).extractfile(member).read()
            if hashlib.sha256(data).hexdigest() != sha:
                raise ValueError("checksum does not match")
            path.write_bytes(data)
            return path
        except Exception as e:  # try the next source, and report them all if none works
            errors.append(f"{url}: {e}")
    raise RuntimeError(f"Could not download {name}:\n" + "\n".join(errors))


class _Onnx:
    def __init__(self, name: str, max_tokens: int):
        import onnxruntime as ort
        from tokenizers import Tokenizer

        options = ort.SessionOptions()
        options.log_severity_level = 3
        options.intra_op_num_threads = os.cpu_count() or 1
        options.enable_cpu_mem_arena = False  # otherwise memory grows to fit the longest batch
        self.session = ort.InferenceSession(
            str(fetch(f"{name}.onnx")), options, providers=["CPUExecutionProvider"])
        self.inputs = {i.name for i in self.session.get_inputs()}
        self.tokenizer = Tokenizer.from_file(str(fetch(f"{name}-tokenizer.json")))
        self.tokenizer.enable_truncation(max_tokens)
        self.tokenizer.enable_padding()

    def run(self, batch):
        enc = self.tokenizer.encode_batch(batch)
        feed = {
            "input_ids": np.array([e.ids for e in enc], dtype=np.int64),
            "attention_mask": np.array([e.attention_mask for e in enc], dtype=np.int64),
            "token_type_ids": np.array([e.type_ids for e in enc], dtype=np.int64),
        }
        out = self.session.run(None, {k: v for k, v in feed.items() if k in self.inputs})[0]
        return out, feed["attention_mask"]


class Embedder(_Onnx):
    """all-MiniLM-L6-v2: one 384-dimensional unit vector per text."""

    MAX_TOKENS = 256  # what the model was trained for; longer text is cut off

    def __init__(self):
        super().__init__("embedder", self.MAX_TOKENS)

    def encode(self, texts: list[str], batch_size: int = 32) -> np.ndarray:
        order = np.argsort([len(t) for t in texts])  # similar lengths together: less padding
        vectors = np.zeros((len(texts), 384), dtype=np.float32)
        for i in range(0, len(texts), batch_size):
            idx = order[i:i + batch_size]
            hidden, mask = self.run([texts[j] for j in idx])
            mask = mask[..., None]
            mean = (hidden * mask).sum(1) / mask.sum(1)
            vectors[idx] = mean / np.linalg.norm(mean, axis=1, keepdims=True)
        return vectors


class Reranker(_Onnx):
    """ms-marco-MiniLM-L-6-v2: reads question and passage together and scores the pair."""

    def __init__(self):
        super().__init__("reranker", 512)

    def score(self, question: str, passages: list[str], batch_size: int = 8) -> np.ndarray:
        order = np.argsort([len(p) for p in passages])
        scores = np.zeros(len(passages), dtype=np.float32)
        for i in range(0, len(passages), batch_size):
            idx = order[i:i + batch_size]
            logits, _ = self.run([(question, passages[j]) for j in idx])
            scores[idx] = logits[:, 0]
        return scores
