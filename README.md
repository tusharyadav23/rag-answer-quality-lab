# RAG Answer Quality Lab

A small question-answering system over 30 Python Enhancement Proposals (PEPs), and the test harness that measures how good it is. It runs on a laptop CPU with no API key.

The harness asks two separate questions: **did we find the right passage?** (hit-rate) and **does the answer stick to what we found?** (faithfulness).

## Results

**Retrieval**, 62 answerable questions, 200-word chunks:

| Method | hit@1 | hit@3 | hit@5 | MRR@10 |
|---|---|---|---|---|
| BM25 | 0.52 | 0.76 | 0.82 | 0.65 |
| Dense (MiniLM) | 0.40 | 0.66 | 0.74 | 0.56 |
| Hybrid | 0.52 | 0.82 | **0.92** | 0.67 |
| Hybrid + rerank | **0.68** | **0.84** | 0.87 | **0.76** |

**Answers**, 42 answerable and 8 unanswerable test questions, using hybrid + rerank:

| Generator | Correct | Faithful | Unanswerable questions refused |
|---|---|---|---|
| Extractive (copies the best sentence) | 48% | 100% by design | 0 of 8 |
| SmolLM2-135M | 29% | 26% | 0 of 8 |
| Extractive + refusal gate | 43% | 100% by design | 6 of 8 |
| SmolLM2-135M + refusal gate | 24% | 33% | 6 of 8 |

Three things stand out:

1. **Reranking makes the top result right more often** (hit@1 from 0.52 to 0.68, p = 0.02). It doesn't clearly improve the top 3, and it slightly lowers hit@5.
2. **A faithful answer can still be wrong.** The extractive system never makes anything up, and it is still wrong on half the questions.
3. **The automatic faithfulness metrics weren't good enough to trust.** Against 107 labelled test claims, the better one reached a kappa of only 0.30. The SmolLM2 faithfulness figures above come from the labels.

[WRITEUP.md](WRITEUP.md) covers what failed and why. [results/RESULTS.md](results/RESULTS.md) has every table, with intervals and ablations.

## Run it

You need Python 3.11 or newer, and about 300 MB for the models. They download on first use and are checked by SHA-256.

```bash
git clone https://github.com/tusharyadav23/rag-answer-quality-lab
cd rag-answer-quality-lab
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python -m pytest -q                                       # seconds, no models needed
python -m raglab.ask "What content type must tools assume if the readme file ends in .rst?"
```

Evaluate:

```bash
python -m raglab.eval report                          # rebuild the tables from saved records, seconds
python -m raglab.eval retrieval                       # about 5 minutes on 2 CPU cores
python -m raglab.eval answers --generator extractive  # 2 minutes
python -m raglab.eval answers --generator smollm2     # 25 minutes
```

`data/claim_labels.csv` belongs to the saved SmolLM2 answers. If you generate new ones and the claims change, those labels need redoing.

To try a bigger model through Groq, set `GROQ_API_KEY` in your shell and use `--generator groq` with either command. That path was tested only against a local stand-in server, so there are no Groq results here.

## How it works

```
30 PEPs -> clean the markup -> 1,208 chunks -> BM25 (top 50)  \
                                            -> MiniLM (top 50) -> rank fusion -> reranker (top 20)
                                                                                      |
                             answer  <-  extractive or LLM  <-  refusal gate  <-  best 3 chunks
```

| Choice | Why |
|---|---|
| PEPs as documents | Public domain, full of exact names and numbers, and some replace older ones, which makes good traps |
| Chunks follow sections and carry the PEP title | Many passages never name their topic. Removing the title cut hit@1 from 0.68 to 0.60 |
| 200 words | 100 was worse. 400 scored about the same but doubles the prompt |
| Rank fusion, not score addition | BM25 scores and cosines are on different scales |
| BM25, fusion and metrics written by hand | They are short, and every number can be traced |
| Evidence quotes as labels, not chunk ids | The same labels work for any chunk size |

| File | What it does |
|---|---|
| `raglab/corpus.py` | Loads, cleans and chunks the PEPs |
| `raglab/models.py` | Downloads, verifies and runs the models |
| `raglab/retrieve.py` | The four retrieval methods |
| `raglab/generate.py` | The three answer generators |
| `raglab/metrics.py` | Hit-rate, correctness, faithfulness, statistics |
| `raglab/eval.py`, `raglab/report.py` | Runs the evaluation and builds the tables |
| `data/questions.jsonl` | 74 questions with evidence quotes, answers and checks |
| `data/claim_labels.csv` | 151 claims labelled supported or not |

## How it is measured

- **Hit-rate:** each question has evidence quotes copied from a PEP. A hit means a retrieved chunk contains one. Questions that need two PEPs need both.
- **Correct:** patterns for the required facts must match the answer. Compared with a reading of 62 SmolLM2 answers, the patterns wrongly passed 4.
- **Faithful:** the answer is split into claims, and each is checked against the retrieved text. *Lexical* counts shared words and requires numbers and identifiers to match. *Semantic* takes the closest sentence by embedding.
- **Dev and test:** 24 dev questions set the two faithfulness thresholds and the refusal gate. Answer scores use the other 50. Nothing was tuned for retrieval, so it uses all 62 answerable questions.

## Limits

- 62 questions is a small set, and most intervals are about 0.2 wide.
- The questions and labels were written by one AI assistant, not by independent people.
- After the first run, 11 missing evidence quotes were added. This raised hit@3 for every method (0.81 to 0.84 for hybrid + rerank) and didn't change their order.
- Some answer patterns were corrected after reading the outputs.
- SmolLM2-135M is tiny. Its scores say little about larger models.

## AI use

Claude (Anthropic) wrote the code, questions, claim labels and documentation, and ran the evaluation. All results come from real runs, and the raw records are in `results/`.

## Licences

Code: MIT. The PEPs are public domain ([data/SOURCES.md](data/SOURCES.md)). Models: [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2), [ms-marco-MiniLM-L-6-v2](https://huggingface.co/Xenova/ms-marco-MiniLM-L-6-v2) and [SmolLM2-135M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct), all Apache 2.0.
