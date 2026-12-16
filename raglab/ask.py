"""Ask one question:  python -m raglab.ask "How many years is each Python version supported?" """
import argparse

from .corpus import load_chunks
from .eval import CHUNK_WORDS, CONTEXT_K
from .generate import REFUSAL, make_generator
from .retrieve import Retriever

GATE = 2.57  # refuse below this reranker score; chosen on the dev questions (results/RESULTS.md)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("question")
    parser.add_argument("--generator", choices=["extractive", "smollm2", "groq"], default="extractive")
    args = parser.parse_args()

    retriever = Retriever(load_chunks(CHUNK_WORDS))
    found = retriever.search(args.question, "hybrid+rerank", CONTEXT_K)
    if found[0][1] < GATE:
        answer = REFUSAL
    else:
        answer = make_generator(args.generator, retriever).answer(args.question, [c for c, _ in found])
    print(f"\n{answer}\n\nSources:")
    for chunk, score in found:
        print(f"  {score:6.2f}  {chunk.header}")


if __name__ == "__main__":
    main()
