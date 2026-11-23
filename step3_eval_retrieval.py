"""
STEP 3 — Score the RETRIEVAL on the golden set (lab 5, part 4: "score the retrieval before you blame the model").

For every question that has gold documents, and for every configuration
    3 chunking strategies  x  3 retrievers (BM25 baseline, dense FAISS, hybrid RRF)
we compute precision@5, recall@5, MRR and nDCG@5.

We also report "context words@5": how many words the top-5 chunks put in the prompt (tokens = money).
Note: every question has 1 or 2 gold documents, so P@5 can never exceed 0.2-0.4 — Recall@5 and MRR are
the informative numbers here.

Relevance is judged at the DOCUMENT level: a retrieved chunk is relevant if it comes from a gold
press release. (Chunk ids differ between strategies; doc ids don't — so the 3 strategies are comparable.)

Run:  python step3_eval_retrieval.py dev     (to choose the configuration)
      python step3_eval_retrieval.py test    (ONCE, at the end, with the chosen configuration)
"""

import json
import math
import sys
from pathlib import Path

import pandas as pd

import retrieval
from tracer import summary

K = 5


# --- The 4 metrics, exactly the lab 5 formulas -----------------------------------------
def precision_at_k(ranked, gold, k=K):
    return len(set(ranked[:k]) & set(gold)) / k


def recall_at_k(ranked, gold, k=K):
    return len(set(ranked[:k]) & set(gold)) / len(set(gold))


def mrr(ranked, gold):
    for i, doc in enumerate(ranked, start=1):
        if doc in gold:
            return 1.0 / i
    return 0.0


def ndcg_at_k(ranked, gold, k=K):
    dcg = sum(1.0 / math.log2(i + 1) for i, doc in enumerate(ranked[:k], start=1) if doc in gold)
    idcg = sum(1.0 / math.log2(i + 1) for i in range(1, min(len(gold), k) + 1))
    return dcg / idcg


# --- Checkpoint: the lab 5 mini-case -----------------------------------------------------
assert precision_at_k(["x", "g1", "g2", "x", "x"], ["g1", "g2"]) == 0.4
assert mrr(["x", "g1", "g2", "x", "x"], ["g1", "g2"]) == 0.5
assert abs(ndcg_at_k(["x", "g1", "g2", "x", "x"], ["g1", "g2"]) - 0.69) < 0.005


def to_doc_ranking(chunk_ids: list[str]) -> list[str]:
    """Chunk ids -> doc ids, best first, each doc once (heic2507#c3 -> heic2507)."""
    docs = []
    for cid in chunk_ids:
        doc = cid.split("#")[0]
        if doc not in docs:
            docs.append(doc)
    return docs


RETRIEVERS = {
    "BM25 (baseline)": lambda q: retrieval.bm25_search(q, 20),
    "dense (FAISS)": lambda q: retrieval.dense_search(q, 20),
    "hybrid (RRF)": lambda q: retrieval.hybrid_search(q, 20),
}

if __name__ == "__main__":
    split = sys.argv[1] if len(sys.argv) > 1 else "dev"
    golden = [json.loads(line) for line in Path(f"eval/golden_{split}.jsonl").read_text().splitlines()]
    golden = [g for g in golden if g.get("gold_docs")]
    print(f"{len(golden)} {split} questions with gold documents")

    rows, per_question = [], []
    for strategy in ["fixed", "paragraph", "document"]:
        retrieval.load_index(strategy)
        for name, search in RETRIEVERS.items():
            scores = []
            for g in golden:
                chunk_ids = search(g["question"])
                ranked = to_doc_ranking(chunk_ids)
                scores.append(
                    {
                        "P@5": precision_at_k(ranked, g["gold_docs"]),
                        "Recall@5": recall_at_k(ranked, g["gold_docs"]),
                        "MRR": mrr(ranked, g["gold_docs"]),
                        "nDCG@5": ndcg_at_k(ranked, g["gold_docs"]),
                        # what the model would have to read: words in the top-5 chunks (= tokens paid)
                        "context words@5": sum(len(retrieval.chunk(c)["text"].split()) for c in chunk_ids[:K]),
                    }
                )
                per_question.append(
                    {
                        "strategy": strategy,
                        "retriever": name,
                        "id": g["id"],
                        "first_gold_rank": next((i + 1 for i, d in enumerate(ranked) if d in g["gold_docs"]), None),
                    }
                )
            mean = pd.DataFrame(scores).mean()
            rows.append({"chunking": strategy, "retriever": name, **mean.round(3).to_dict()})
            print(f"  {strategy:>9} | {name:<16} | " + " | ".join(f"{k} {v:.3f}" for k, v in mean.items()))

    table = pd.DataFrame(rows)
    Path("results").mkdir(exist_ok=True)
    table.to_csv(f"results/retrieval_{split}.csv", index=False)
    pd.DataFrame(per_question).to_csv(f"results/retrieval_{split}_per_question.csv", index=False)
    print("\n" + table.to_markdown(index=False))
    print("\nCost of the query embeddings:", summary())
