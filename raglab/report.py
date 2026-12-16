"""Build results/RESULTS.md from the saved records. No model is run here."""
import csv
from collections import Counter, defaultdict

import numpy as np

from . import metrics
from .eval import CHUNK_WORDS, CONTEXT_K, RESULTS, ROOT, questions, read_jsonl
from .retrieve import METHODS

LABELS = ROOT / "data" / "claim_labels.csv"


def table(header: list[str], rows: list[list]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    return "\n".join(lines + ["| " + " | ".join(str(c) for c in row) + " |" for row in rows])


def percent(values) -> str:
    values = list(values)
    return f"{100 * sum(values) / len(values):.0f}% ({sum(values)}/{len(values)})" if values else "n/a"


def interval(values) -> str:
    mean, low, high = metrics.bootstrap(values)
    return f"{mean:.2f} [{low:.2f}, {high:.2f}]"


def p_value(a, b) -> str:
    p = metrics.paired_p(a, b)
    return "<0.001" if p < 0.001 else f"{p:.3f}"


# ---------- retrieval ----------

def hit(rows, k):
    return [int(r["rank"] is not None and r["rank"] <= k) for r in rows]


def mrr(rows):
    return float(np.mean([1 / r["rank"] if r["rank"] else 0 for r in rows]))


def retrieval_section(rows) -> str:
    def pick(method, words=CHUNK_WORDS, header=True):
        return [r for r in rows if (r["method"], r["chunk_words"], r["header"]) == (method, words, header)]

    main = {m: pick(m) for m in METHODS}
    n = len(main["bm25"])
    best = main["hybrid+rerank"]
    out = [f"## 1. Retrieval\n\n{n} answerable questions, {CHUNK_WORDS}-word chunks. A hit means the "
           "labelled evidence is in the top k. Brackets are 95% bootstrap intervals; p compares hit@1 "
           "with hybrid+rerank (paired sign-flip test).\n",
           table(["Method", "hit@1", "hit@3", "hit@5", "hit@10", "MRR@10", "p (hit@1)", "median ms"], [
               [m, f"{np.mean(hit(r, 1)):.2f}", interval(hit(r, 3)), f"{np.mean(hit(r, 5)):.2f}",
                f"{np.mean(hit(r, 10)):.2f}", f"{mrr(r):.2f}",
                "-" if m == "hybrid+rerank" else p_value(hit(best, 1), hit(r, 1)),
                f"{np.median([x['ms'] for x in r]):.0f}"] for m, r in main.items()])]
    kinds = Counter(r["type"] for r in best)
    out.append("\n### hit@3 by question type\n")
    out.append(table(["Type", "n", *METHODS], [
        [t, c, *(f"{np.mean(hit([r for r in main[m] if r['type'] == t], 3)):.2f}" for m in METHODS)]
        for t, c in kinds.most_common()]))
    out.append("\n### Ablations\n")
    configs = [(w, h, m) for m in ("dense", "hybrid+rerank")
               for w, h in ((100, True), (200, True), (400, True), (200, False))]
    out.append(table(["Method", "Chunk words", "Section header in chunk", "hit@1", "hit@3", "MRR@10"], [
        [m, w, "yes" if h else "no", f"{np.mean(hit(pick(m, w, h), 1)):.2f}",
         f"{np.mean(hit(pick(m, w, h), 3)):.2f}", f"{mrr(pick(m, w, h)):.2f}"] for w, h, m in configs]))
    return "\n".join(out)


# ---------- does the faithfulness metric agree with a reader? ----------

def load_labels():
    return {(r["generator"], r["condition"], r["id"], int(r["claim"])): r["supported"] == "1"
            for r in csv.DictReader(open(LABELS, encoding="utf-8"))}


def calibrate(answers):
    """Pick each metric's threshold on dev labels, then score it on test labels."""
    labels, points = load_labels(), defaultdict(list)
    for (generator, condition, qid, i), label in labels.items():
        row = answers[generator][condition][qid]
        points[row["split"]].append((row["claims"][i], label))
    chosen, rows = {}, []
    for metric in ("lexical", "semantic"):
        def predict(split, threshold):
            return [c[metric] >= threshold for c, _ in points[split]]
        dev, test = ([y for _, y in points[s]] for s in ("dev", "test"))
        grid = np.round(np.arange(0.30, 1.001, 0.05), 2)
        chosen[metric] = float(max(grid, key=lambda t: (metrics.kappa(predict("dev", t), dev), t)))
        guess = predict("test", chosen[metric])
        wrong_pass = sum(g and not y for g, y in zip(guess, test))
        wrong_fail = sum(y and not g for g, y in zip(guess, test))
        rows.append([metric, f"{chosen[metric]:.2f}", f"{metrics.kappa(predict('dev', chosen[metric]), dev):.2f}",
                     f"{metrics.kappa(guess, test):.2f}", f"{np.mean(np.array(guess) == test):.0%}",
                     f"{wrong_pass} of {len(test) - sum(test)}", f"{wrong_fail} of {sum(test)}"])
    text = (f"## 2. Can the faithfulness metric be trusted?\n\n{len(points['dev']) + len(points['test'])} "
            f"claims from SmolLM2 (hybrid+rerank) were labelled supported or not by Claude, an AI assistant, which "
            f"read each claim against the retrieved text ({len(points['dev'])} dev, "
            f"{len(points['test'])} test). Thresholds were chosen on dev only; the last four columns are test.\n\n"
            + table(["Metric", "Threshold", "Kappa (dev)", "Kappa (test)", "Agreement",
                     "Unsupported claims passed", "Supported claims failed"], rows))
    return chosen, text


# ---------- answers ----------

def pick_gate(rows) -> float:
    """Refuse when the best reranker score is below this value. Chosen on dev."""
    dev = [r for r in rows if r["split"] == "dev"]

    def balanced(t):
        yes = [r["top_score"] >= t for r in dev if r["type"] != "unanswerable"]
        no = [r["top_score"] < t for r in dev if r["type"] == "unanswerable"]
        return (np.mean(yes) + np.mean(no)) / 2
    scores = sorted(r["top_score"] for r in dev)
    return max([(a + b) / 2 for a, b in zip(scores, scores[1:])], key=balanced)


def judge(rows, by_id, thresholds, gate=None):
    """Add refused / correct / one faithfulness score per metric to each record."""
    labels, out = load_labels(), []
    for r in rows:
        refused = metrics.is_refusal(r["answer"]) or (gate is not None and r["top_score"] < gate)
        keys = [(r["generator"], r["condition"], r["id"], i) for i in range(len(r["claims"]))]
        scores = {}
        if not refused and keys:
            scores = {m: float(np.mean([c[m] >= t for c in r["claims"]])) for m, t in thresholds.items()}
            if keys[0] in labels:
                scores["read"] = float(np.mean([labels[k] for k in keys]))
        out.append({**r, "refused": refused, "scores": scores,
                    "correct": not refused and r["type"] != "unanswerable"
                    and metrics.is_correct(by_id[r["id"]], r["answer"])})
    return out


def answer_row(name, rows):
    can = [r for r in rows if r["type"] != "unanswerable"]
    cannot = [r for r in rows if r["type"] == "unanswerable"]

    def faithful(metric):
        values = [r["scores"][metric] for r in rows if metric in r["scores"]]
        return interval(values) if values else "-"
    return [name, percent(r["correct"] for r in can), faithful("read"), faithful("lexical"),
            faithful("semantic"), percent(r["refused"] for r in can), percent(r["refused"] for r in cannot)]


def build():
    by_id = {q["id"]: q for q in questions()}
    answers = {}
    for path in sorted(RESULTS.glob("answers-*.jsonl")):
        grouped = defaultdict(dict)
        for r in read_jsonl(path):
            grouped[r["condition"]][r["id"]] = {**r, "generator": path.stem.removeprefix("answers-")}
        answers[path.stem.removeprefix("answers-")] = grouped

    parts = ["# Results\n\nMade by `python -m raglab.eval report` from the records in this folder.",
             retrieval_section(read_jsonl(RESULTS / "retrieval.jsonl"))]
    thresholds, text = calibrate(answers)
    parts.append(text)

    gate = pick_gate(list(answers["smollm2"]["hybrid+rerank"].values()))
    rows, judged = [], {}
    for generator, conditions in answers.items():
        for condition, records in conditions.items():
            test = [r for r in records.values() if r["split"] == "test"]
            rows.append(answer_row(f"{generator}, {condition}", judge(test, by_id, thresholds)))
            if condition == "hybrid+rerank":
                gated = judge(test, by_id, thresholds, gate)
                judged[generator] = gated
                rows.append(answer_row(f"{generator}, {condition} + refusal gate", gated))
    test_n = Counter(q["type"] == "unanswerable" for q in by_id.values() if q["split"] == "test")
    parts.append(
        f"## 3. Answers\n\nTest split: {test_n[False]} answerable and {test_n[True]} unanswerable questions, "
        f"{CONTEXT_K} chunks of context. `oracle` skips retrieval and hands the generator the labelled "
        f"evidence. Faithfulness is the average share of an answer's claims that the context supports, with a 95% "
        f"interval. The `read` column comes from the labels and is the one to trust; the other two are the "
        f"automatic metrics from section 2. The refusal gate answers only if the best reranker score is at "
        f"least {gate:.2f} (chosen on dev).\n\n"
        + table(["System", "Correct", "Faithful (read)", "Faithful (lexical)", "Faithful (semantic)",
                 "Wrongly refused", "Rightly refused"], rows))

    causes = []
    for generator, records in judged.items():
        can = [r for r in records if r["type"] != "unanswerable"]
        c = Counter("correct" if r["correct"] else
                    "refused by the gate or model" if r["refused"] else
                    "evidence not retrieved" if not r["evidence_in_context"] else
                    "evidence retrieved, answer wrong" for r in can)
        causes.append([generator] + [c[k] for k in ("correct", "evidence retrieved, answer wrong",
                                                    "evidence not retrieved", "refused by the gate or model")])
    parts.append("## 4. Where the answers go wrong\n\nhybrid+rerank with the gate, answerable test questions.\n\n"
                 + table(["Generator", "Correct", "Evidence retrieved, answer wrong",
                          "Evidence not retrieved", "Refused"], causes))
    (RESULTS / "RESULTS.md").write_text("\n\n".join(parts) + "\n", encoding="utf-8")
    print(f"Wrote {RESULTS / 'RESULTS.md'}")
