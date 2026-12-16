"""The measurements. No LLM judges anything here, so every score can be traced by hand."""
import re

import numpy as np

from .corpus import Chunk, clean, normalise
from .generate import split_sentences
from .retrieve import tokenize


# ---------- retrieval ----------

def contains(chunk: Chunk, evidence: dict) -> bool:
    return (chunk.pep == evidence["pep"]
            and normalise(clean(evidence["quote"])) in normalise(chunk.body))


def evidence_rank(question: dict, chunks: list[Chunk]) -> float:
    """Rank at which all the evidence has been seen (infinity if it never is).

    `evidence` is a list of groups. Every group is needed; inside a group any one
    quote is enough, because the PEPs often state the same fact twice.
    """
    ranks = []
    for group in question["evidence"]:
        hits = [i for i, c in enumerate(chunks, 1) if any(contains(c, e) for e in group)]
        ranks.append(hits[0] if hits else float("inf"))
    return max(ranks)


# ---------- answers ----------

def is_refusal(answer: str) -> bool:
    return bool(re.search(
        r"(can't|can’t|cannot|could not|couldn't) find|no information"
        r"|(context|documents?|text) (does not|doesn't|do not) \w+", answer, re.I))


def is_correct(question: dict, answer: str) -> bool:
    """Every required fact (a regular expression) must appear in the answer."""
    return all(re.search(f, answer, re.I | re.M) for f in question["facts"])


def claims(answer: str) -> list[str]:
    """The distinct statements in an answer.

    Left out: code blocks, lead-ins such as "Here's an example:", repeats (small models
    loop, and one sentence said five times is one claim), and a last sentence that the
    token limit cut off.
    """
    found = split_sentences(re.sub(r"```.*?(```|\Z)", "\n\n", answer, flags=re.S))
    if len(found) > 1 and not re.search(r"[.!?:)\"'`]$", found[-1]):
        found = found[:-1]
    unique = {}
    for s in found:
        unique.setdefault(normalise(s), s)
    return [s for s in unique.values()
            if not s.endswith(":") and not re.match(r"(async )?def |class |import ", s)]


def hard_tokens(text: str) -> set[str]:
    """Tokens that must match exactly: numbers, snake_case, CamelCase and --flags."""
    found = re.findall(r"--[a-z][\w-]+|\b\w*\d\w*\b|\b\w+_\w+\b|\b[A-Z]\w*[a-z][A-Z]\w*\b", text)
    return {t.lower() for t in found}


def lexical_support(claim: str, context: str) -> float:
    """Share of the claim's content words found in the context, or 0 if a number or
    identifier in the claim is missing from it."""
    if not all(t in context.lower() for t in hard_tokens(claim)):
        return 0.0
    words = set(tokenize(claim))
    if not words:
        return 1.0
    stems = {w[:5] for w in tokenize(context)}  # crude stemming: deprecated ~ deprecation
    return sum(w[:5] in stems for w in words) / len(words)


def semantic_support(claim: str, context_sentences: np.ndarray, embedder) -> float:
    """Highest cosine between the claim and any sentence of the context."""
    return float((context_sentences @ embedder.encode([claim])[0]).max())


# ---------- statistics ----------

def bootstrap(values, rounds: int = 5000, seed: int = 0) -> tuple[float, float, float]:
    """Mean with a 95% bootstrap interval."""
    values = np.asarray(values, dtype=float)
    if len(values) == 0:
        return float("nan"), float("nan"), float("nan")
    means = np.random.default_rng(seed).choice(values, (rounds, len(values))).mean(1)
    return float(values.mean()), *(float(x) for x in np.percentile(means, [2.5, 97.5]))


def paired_p(a, b, rounds: int = 10000, seed: int = 0) -> float:
    """Two-sided sign-flip test on paired per-question scores."""
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    flips = np.random.default_rng(seed).choice([-1, 1], (rounds, len(d)))
    return float((np.abs((flips * d).mean(1)) >= abs(d.mean()) - 1e-12).mean())


def kappa(a, b) -> float:
    """Cohen's kappa: agreement beyond what chance would give."""
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    observed = (a == b).mean()
    chance = a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean())
    return float((observed - chance) / (1 - chance)) if chance < 1 else float("nan")
