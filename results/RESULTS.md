# Results

Made by `python -m raglab.eval report` from the records in this folder.

## 1. Retrieval

62 answerable questions, 200-word chunks. A hit means the labelled evidence is in the top k. Brackets are 95% bootstrap intervals; p compares hit@1 with hybrid+rerank (paired sign-flip test).

| Method | hit@1 | hit@3 | hit@5 | hit@10 | MRR@10 | p (hit@1) | median ms |
|---|---|---|---|---|---|---|---|
| bm25 | 0.52 | 0.76 [0.65, 0.85] | 0.82 | 0.90 | 0.65 | 0.021 | 0 |
| dense | 0.40 | 0.66 [0.55, 0.77] | 0.74 | 0.90 | 0.56 | <0.001 | 4 |
| hybrid | 0.52 | 0.82 [0.73, 0.90] | 0.92 | 0.94 | 0.67 | 0.022 | 5 |
| hybrid+rerank | 0.68 | 0.84 [0.74, 0.92] | 0.87 | 0.92 | 0.76 | - | 836 |

### hit@3 by question type

| Type | n | bm25 | dense | hybrid | hybrid+rerank |
|---|---|---|---|---|---|
| lookup | 30 | 0.97 | 0.87 | 1.00 | 0.97 |
| paraphrase | 19 | 0.47 | 0.47 | 0.53 | 0.68 |
| superseded | 6 | 0.50 | 0.67 | 0.83 | 0.83 |
| code_or_table | 4 | 1.00 | 0.50 | 1.00 | 1.00 |
| multi | 3 | 0.67 | 0.00 | 0.67 | 0.33 |

### Ablations

| Method | Chunk words | Section header in chunk | hit@1 | hit@3 | MRR@10 |
|---|---|---|---|---|---|
| dense | 100 | yes | 0.29 | 0.63 | 0.47 |
| dense | 200 | yes | 0.40 | 0.66 | 0.56 |
| dense | 400 | yes | 0.44 | 0.65 | 0.58 |
| dense | 200 | no | 0.37 | 0.63 | 0.53 |
| hybrid+rerank | 100 | yes | 0.56 | 0.76 | 0.68 |
| hybrid+rerank | 200 | yes | 0.68 | 0.84 | 0.76 |
| hybrid+rerank | 400 | yes | 0.66 | 0.85 | 0.76 |
| hybrid+rerank | 200 | no | 0.60 | 0.82 | 0.72 |

## 2. Can the faithfulness metric be trusted?

151 claims from SmolLM2 (hybrid+rerank) were labelled supported or not by Claude, an AI assistant, which read each claim against the retrieved text (44 dev, 107 test). Thresholds were chosen on dev only; the last four columns are test.

| Metric | Threshold | Kappa (dev) | Kappa (test) | Agreement | Unsupported claims passed | Supported claims failed |
|---|---|---|---|---|---|---|
| lexical | 0.85 | 0.52 | 0.10 | 59% | 34 of 85 | 10 of 22 |
| semantic | 0.85 | 0.33 | 0.30 | 82% | 3 of 85 | 16 of 22 |

## 3. Answers

Test split: 42 answerable and 8 unanswerable questions, 3 chunks of context. `oracle` skips retrieval and hands the generator the labelled evidence. Faithfulness is the average share of an answer's claims that the context supports, with a 95% interval. The `read` column comes from the labels and is the one to trust; the other two are the automatic metrics from section 2. The refusal gate answers only if the best reranker score is at least 2.57 (chosen on dev).

| System | Correct | Faithful (read) | Faithful (lexical) | Faithful (semantic) | Wrongly refused | Rightly refused |
|---|---|---|---|---|---|---|
| extractive, hybrid+rerank | 48% (20/42) | - | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 0% (0/42) | 0% (0/8) |
| extractive, hybrid+rerank + refusal gate | 43% (18/42) | - | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 24% (10/42) | 75% (6/8) |
| extractive, oracle | 69% (29/42) | - | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 0% (0/42) | n/a |
| smollm2, bm25 | 19% (8/42) | - | 0.40 [0.28, 0.52] | 0.11 [0.04, 0.19] | 0% (0/42) | 0% (0/8) |
| smollm2, dense | 19% (8/42) | - | 0.33 [0.21, 0.46] | 0.13 [0.05, 0.23] | 0% (0/42) | 0% (0/8) |
| smollm2, hybrid | 36% (15/42) | - | 0.36 [0.24, 0.47] | 0.07 [0.03, 0.12] | 0% (0/42) | 0% (0/8) |
| smollm2, hybrid+rerank | 29% (12/42) | 0.26 [0.16, 0.37] | 0.36 [0.25, 0.48] | 0.08 [0.03, 0.14] | 0% (0/42) | 0% (0/8) |
| smollm2, hybrid+rerank + refusal gate | 24% (10/42) | 0.33 [0.19, 0.47] | 0.45 [0.31, 0.58] | 0.11 [0.03, 0.19] | 24% (10/42) | 75% (6/8) |
| smollm2, oracle | 36% (15/42) | - | 0.39 [0.25, 0.53] | 0.17 [0.08, 0.29] | 0% (0/42) | n/a |

## 4. Where the answers go wrong

hybrid+rerank with the gate, answerable test questions.

| Generator | Correct | Evidence retrieved, answer wrong | Evidence not retrieved | Refused |
|---|---|---|---|---|
| extractive | 18 | 10 | 4 | 10 |
| smollm2 | 10 | 19 | 3 | 10 |
