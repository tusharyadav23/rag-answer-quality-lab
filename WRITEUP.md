# What failed and why

The system answers questions over 30 PEPs. These are the failures that mattered, with the question ids so you can look them up in `results/`.

## 1. The faithfulness metric didn't hold up

The first metric counted how many of a claim's words appear in the retrieved text. On the dev labels it looked usable (kappa 0.52). On the test labels it fell to 0.10, barely better than chance, and it passed 34 of 85 unsupported claims.

**Why:** a small model builds false sentences out of the right words. In q19, "The authors chose to use JSON instead of TOML" scores 100%, because every word is in the passage. Only the meaning is reversed. It also fails true answers: "5 years" scores 0 when the source says "five years".

Comparing embeddings did better (kappa 0.30) but was too strict, failing 16 of 22 supported claims. So the reported faithfulness for SmolLM2 comes from labels, and the metric scores are shown beside it.

## 2. Faithful answers were still wrong

The extractive system copies a sentence, so it can't invent anything. It was right 48% of the time.

**Why:** it often picks a sentence beside the answer. For q10 it copies "the following suffixes are permitted and MUST be ordered as shown" without the list that follows. Other sentences are out of date. Asked whether backslashes are allowed in f-string expressions (q15), it quotes PEP 498, which says no. PEP 701 later changed that. The system knows each PEP's number but not which one replaced which.

## 3. The language model was the weakest part

Given the correct passage directly, SmolLM2 was right on only 36% of questions, against 69% for copying a sentence (p = 0.002). Better retrieval can't fix that.

**Why:** with 135 million parameters it loops, repeating itself in 18 of 74 answers, and it ignores instructions. It was told to refuse when the context had no answer, and it never did, in 358 tries.

## 4. Everyday wording defeated retrieval

Hit@3 was 0.97 on questions that use the PEP's own words and 0.68 on paraphrases. "How can I let callers leave out any key of a typed dictionary?" (q32) was missed by all four methods, because the PEP calls this "totality".

The reranker helped overall but also did damage: it moved the right passage out of the top 3 for q44, q47 and q60. Two of the three questions that need two PEPs also failed, since it scores each passage alone and never asks whether the set is complete.

## 5. Refusing costs correct answers

Refusing when the best reranker score is low caught 6 of 8 unanswerable questions, but also refused 10 of 42 answerable ones, 6 of which had the right passage. The score measures how similar the wording is, not whether an answer is there.

## 6. Mistakes in the harness itself

- **Missing labels:** 11 passages that did answer a question weren't marked as evidence, so good results counted as misses. They were found by reading the misses.
- **Cut-off chunks:** 30% of the 200-word chunks are longer than the embedding model's 256-token limit, mostly those with code, so their ends are invisible to dense search. This isn't fixed.
- **Memory:** the first version loaded a new copy of each model per experiment and ran out of memory. Models are now shared.

## What to improve next

1. Use a stronger LLM or an entailment model as the faithfulness judge, and accept it only if it agrees with the labels.
2. Have a second person label the claims, to see how much two readers agree.
3. Record which PEP replaces which, and prefer the newer one.
4. Chunk by tokens, not words.
5. Split two-part questions and search for each part.
