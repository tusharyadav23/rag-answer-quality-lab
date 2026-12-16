"""Evaluation harness.

    python -m raglab.eval retrieval                     hit-rate and MRR for every method
    python -m raglab.eval answers --generator smollm2   generate and score answers
    python -m raglab.eval score                         score saved answers again, without an LLM
    python -m raglab.eval report                        rebuild results/RESULTS.md

`retrieval` and `answers` save one raw record per question in results/, so any number in
the report can be traced to the question behind it. `report` only reads those files.
"""
import argparse
import json
import time
from pathlib import Path

from . import metrics
from .corpus import load_chunks
from .generate import make_generator, split_sentences
from .retrieve import METHODS, Retriever, get_embedder

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
CONTEXT_K = 3  # chunks given to the generator
CHUNK_WORDS = 200


def questions() -> list[dict]:
    return [json.loads(line) for line in open(ROOT / "data" / "questions.jsonl", encoding="utf-8")]


def write_jsonl(path: Path, rows: list[dict]):
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in open(path, encoding="utf-8")]


def run_retrieval():
    answerable = [q for q in questions() if q["evidence"]]
    # The main comparison, then two ablations: chunk size and the section header.
    runs = [(CHUNK_WORDS, True, m) for m in METHODS]
    runs += [(w, True, m) for w in (100, 400) for m in ("dense", "hybrid+rerank")]
    runs += [(CHUNK_WORDS, False, m) for m in ("dense", "hybrid+rerank")]
    rows, cache = [], {}
    for words, header, method in runs:
        if (words, header) not in cache:
            cache[words, header] = Retriever(load_chunks(words), header)
        retriever = cache[words, header]
        for q in answerable:
            start = time.perf_counter()
            found = retriever.search(q["question"], method, 10)
            ms = (time.perf_counter() - start) * 1000
            rank = metrics.evidence_rank(q, [c for c, _ in found])
            rows.append({"id": q["id"], "type": q["type"], "chunk_words": words, "header": header,
                         "method": method, "rank": None if rank == float("inf") else rank,
                         "top": [c.id for c, _ in found[:3]], "ms": round(ms, 1)})
        ranks = [r["rank"] for r in rows[-len(answerable):]]
        print(f"{words:>4} words, header={header}, {method:<14} "
              f"hit@3 = {sum(bool(r) and r <= 3 for r in ranks) / len(ranks):.3f}", flush=True)
    write_jsonl(RESULTS / "retrieval.jsonl", rows)


def gold_chunks(q: dict, chunks: list) -> list:
    """The `oracle` condition: hand the generator one chunk holding each piece of evidence."""
    out = []
    for group in q["evidence"]:
        out.append(next(c for e in group for c in chunks if metrics.contains(c, e)))
    return out


def run_answers(generator: str):
    retriever = Retriever(load_chunks(CHUNK_WORDS))
    model = make_generator(generator, retriever)
    conditions = ("hybrid+rerank", "oracle") if generator == "extractive" else (*METHODS, "oracle")
    rows = []
    for condition in conditions:
        for q in questions():
            if condition == "oracle":
                if not q["evidence"]:
                    continue
                chunks, score = gold_chunks(q, retriever.chunks), None
            else:
                found = retriever.search(q["question"], condition, CONTEXT_K)
                chunks, score = [c for c, _ in found], found[0][1]
            start = time.perf_counter()
            answer = model.answer(q["question"], chunks)
            seconds = time.perf_counter() - start
            rows.append({
                "id": q["id"], "type": q["type"], "split": q["split"], "condition": condition,
                "question": q["question"], "chunks": [c.id for c in chunks], "top_score": score,
                "answer": answer, "seconds": round(seconds, 2),
                "evidence_in_context":
                    bool(q["evidence"]) and metrics.evidence_rank(q, chunks) <= len(chunks)})
        write_jsonl(RESULTS / f"answers-{generator}.jsonl", rows)  # saved after every condition
        print(f"{generator}: finished {condition}", flush=True)
    run_score()


def run_score():
    """Split every saved answer into claims and measure how well its context supports them."""
    chunks = {c.id: c for c in load_chunks(CHUNK_WORDS)}
    embedder = get_embedder()
    for path in sorted(RESULTS.glob("answers-*.jsonl")):
        rows = read_jsonl(path)
        for r in rows:
            context = "\n\n".join(f"{chunks[c].header}\n{chunks[c].body}" for c in r["chunks"])
            found = metrics.claims(r["answer"])
            vectors = embedder.encode(split_sentences(context)) if found else None
            r["claims"] = [{"text": c, "lexical": round(metrics.lexical_support(c, context), 3),
                            "semantic": round(metrics.semantic_support(c, vectors, embedder), 3)}
                           for c in found]
        write_jsonl(path, rows)
        print(f"Scored {path.name}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=["retrieval", "answers", "score", "report"])
    parser.add_argument("--generator", choices=["extractive", "smollm2", "groq"], default="smollm2")
    args = parser.parse_args()
    RESULTS.mkdir(exist_ok=True)
    if args.step == "retrieval":
        run_retrieval()
    elif args.step == "answers":
        run_answers(args.generator)
    elif args.step == "score":
        run_score()
    else:
        from .report import build
        build()


if __name__ == "__main__":
    main()
