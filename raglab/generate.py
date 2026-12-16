"""Turn retrieved chunks into an answer.

extractive  copies the sentence the reranker likes best. It can't invent anything,
            so it is the control: its faithfulness should come out near 100%.
smollm2     SmolLM2-135M-Instruct, run locally. No API key.
groq        any model on Groq's OpenAI-compatible API. Needs GROQ_API_KEY.
"""
import json
import os
import re
import urllib.request

from .corpus import Chunk
from .models import fetch

REFUSAL = "I can't find that in the documents."
SYSTEM = (
    "Answer the question using only the context. Reply in one or two short sentences. "
    f'If the context does not contain the answer, reply exactly: "{REFUSAL}"')


def split_sentences(text: str) -> list[str]:
    """Split on sentence ends and blank lines. Good enough for short technical prose."""
    out = []
    for para in re.split(r"\n\s*\n", text):
        para = re.sub(r"\s+", " ", para).strip()
        out += re.split(r"(?<=[.!?:])\s+(?=[A-Z\"'`(])", para)
    return [s.strip() for s in out if s.strip()]


def messages(question: str, chunks: list[Chunk]) -> list[dict]:
    context = "\n\n".join(f"[{c.header}]\n{c.body}" for c in chunks)
    return [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"}]


class Extractive:
    name = "extractive"

    def __init__(self, reranker):
        self.reranker = reranker

    def answer(self, question, chunks):
        sentences = [s for c in chunks for s in split_sentences(c.body) if len(s.split()) > 2]
        if not sentences:
            return REFUSAL
        return sentences[int(self.reranker.score(question, sentences).argmax())]


class SmolLM2:
    name = "smollm2"

    def __init__(self):
        import xllamacpp

        p = xllamacpp.CommonParams()
        p.model.path = str(fetch("smollm2.gguf"))
        p.n_ctx, p.n_parallel, p.n_gpu_layers = 8192, 1, 0
        p.cpuparams.n_threads = os.cpu_count() or 2
        p.verbosity, p.warmup = -1, False
        self.server = xllamacpp.Server(p)

    def answer(self, question, chunks):
        r = self.server.handle_chat_completions({
            "messages": messages(question, chunks),
            "temperature": 0, "seed": 0, "max_tokens": 96, "cache_prompt": False})
        if "choices" not in r:
            raise RuntimeError(f"SmolLM2 failed: {r}")
        return r["choices"][0]["message"]["content"].strip()


class Groq:
    name = "groq"

    def __init__(self):
        self.key = os.environ.get("GROQ_API_KEY")
        if not self.key:
            raise SystemExit("Set the GROQ_API_KEY environment variable first (see README).")
        self.model = os.environ.get("GROQ_MODEL", "openai/gpt-oss-120b")
        self.url = os.environ.get("GROQ_BASE_URL", "https://api.groq.com/openai/v1")

    def answer(self, question, chunks):
        request = urllib.request.Request(
            f"{self.url}/chat/completions",
            data=json.dumps({"model": self.model, "temperature": 0, "max_completion_tokens": 1024,
                             "messages": messages(question, chunks)}).encode(),
            headers={"Authorization": f"Bearer {self.key}", "Content-Type": "application/json",
                     "User-Agent": "rag-answer-quality-lab"})
        with urllib.request.urlopen(request, timeout=60) as r:
            return json.load(r)["choices"][0]["message"]["content"].strip()


def make_generator(name: str, retriever):
    if name == "extractive":
        return Extractive(retriever.reranker)
    return {"smollm2": SmolLM2, "groq": Groq}[name]()
