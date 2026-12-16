"""Four ways to rank chunks: BM25, dense vectors, both fused, and fused + reranked."""
import hashlib
import math
import re
from collections import Counter, defaultdict
from functools import cache

import numpy as np

from .corpus import Chunk
from .models import CACHE, Embedder, Reranker

STOP = set("a an and are as at be by can do does for from how i if in is it its my of on or "
           "should that the this to was what when which who why will with you your".split())


def tokenize(text: str) -> list[str]:
    """Lower-case words. snake_case names are kept whole and also split into parts."""
    out = []
    for word in re.findall(r"[a-z0-9_]+", text.lower()):
        if word in STOP:
            continue
        out.append(word)
        if "_" in word:
            out += [p for p in word.split("_") if p]
    return out


class BM25:
    def __init__(self, texts: list[str], k1: float = 1.5, b: float = 0.75):
        docs = [Counter(tokenize(t)) for t in texts]
        lengths = np.array([sum(d.values()) for d in docs], dtype=float)
        self.n = len(docs)
        norm = k1 * (1 - b + b * lengths / lengths.mean())
        postings = defaultdict(list)
        for i, doc in enumerate(docs):
            for term, tf in doc.items():
                postings[term].append((i, tf * (k1 + 1) / (tf + norm[i])))
        self.postings = {
            term: (math.log(1 + (self.n - len(p) + 0.5) / (len(p) + 0.5)), p)
            for term, p in postings.items()}

    def scores(self, query: str) -> np.ndarray:
        s = np.zeros(self.n)
        for term in set(tokenize(query)):
            idf, postings = self.postings.get(term, (0.0, ()))
            for i, weight in postings:
                s[i] += idf * weight
        return s


def rrf(rankings: list[list[int]], k: int = 60) -> list[int]:
    """Reciprocal rank fusion. It uses ranks only, because BM25 scores and cosines
    are on different scales and can't be added directly."""
    score = defaultdict(float)
    for ranking in rankings:
        for rank, i in enumerate(ranking, 1):
            score[i] += 1 / (k + rank)
    return sorted(score, key=lambda i: (-score[i], i))


# One copy of each model per process, shared by every index the ablations build.
get_embedder = cache(Embedder)
get_reranker = cache(Reranker)

METHODS = ("bm25", "dense", "hybrid", "hybrid+rerank")


class Retriever:
    POOL = 50        # candidates taken from each first-stage method
    RERANK_TOP = 20  # candidates the reranker reads

    def __init__(self, chunks: list[Chunk], use_header: bool = True):
        self.chunks = chunks
        self.texts = [f"{c.header}\n{c.body}" if use_header else c.body for c in chunks]
        self.bm25 = BM25(self.texts)
        self.embedder = get_embedder()
        key = hashlib.sha256("\0".join(self.texts).encode()).hexdigest()[:16]
        path = CACHE / f"vectors-{key}.npy"
        if path.exists():
            self.vectors = np.load(path)
        else:
            self.vectors = self.embedder.encode(self.texts)
            np.save(path, self.vectors)

    @property
    def reranker(self) -> Reranker:
        return get_reranker()

    def search(self, question: str, method: str = "hybrid+rerank", k: int = 10):
        """Return [(chunk, score), ...], best first."""
        if method not in METHODS:
            raise ValueError(f"method must be one of {METHODS}")
        sparse = dense = None
        if method != "dense":
            s = self.bm25.scores(question)
            sparse = [int(i) for i in np.argsort(-s, kind="stable")[:self.POOL] if s[i] > 0]
            if method == "bm25":
                return [(self.chunks[i], float(s[i])) for i in sparse[:k]]
        d = self.vectors @ self.embedder.encode([question])[0]
        dense = [int(i) for i in np.argsort(-d, kind="stable")[:self.POOL]]
        if method == "dense":
            return [(self.chunks[i], float(d[i])) for i in dense[:k]]
        fused = rrf([sparse, dense])
        if method == "hybrid":
            return [(self.chunks[i], 1 / (r + 1)) for r, i in enumerate(fused[:k])]
        pool = fused[:self.RERANK_TOP]
        scores = self.reranker.score(question, [self.texts[i] for i in pool])
        order = np.argsort(-scores, kind="stable")[:k]
        return [(self.chunks[pool[j]], float(scores[j])) for j in order]
