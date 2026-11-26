"""
STEP 3 — Score the RETRIEVAL on the golden set (score the retrieval before you blame the model).

Why measure retrieval alone? If the right press release is not in the top results, even a perfect LLM
cannot answer. Scoring the search first tells us WHERE an error comes from (search or model).

For every question that has gold documents, and for every configuration
    3 chunking strategies  x  3 retrievers (BM25 baseline, dense FAISS, hybrid RRF)  =  9 configurations
we compute precision@5, recall@5, MRR and nDCG@5.

We also report "context words@5": how many words the top-5 chunks put in the prompt (tokens = money).
Note: every question of our golden set has exactly 1 gold document, so P@5 can never exceed 1/5 = 0.2 —
Recall@5 and MRR are the informative numbers here.

Relevance is judged at the DOCUMENT level: a retrieved chunk is relevant if it comes from a gold
press release. (Chunk ids differ between strategies; doc ids don't — so the 3 strategies are comparable.)

Dev vs test:
  dev  (17 questions with a gold document) -> we look at it as often as we want and CHOOSE the configuration;
  test (16 questions with a gold document) -> frozen early, run ONCE at the end with the chosen configuration.
  If we chose on test, the test score would be too optimistic (we would have tuned on it): test must stay
  "unseen" to give an honest estimate of the quality on new questions.

Inputs:  eval/golden_<split>.jsonl, data/chunks_*.jsonl + data/vectors_*.npy (step 2)
Outputs: results/retrieval_<split>.csv (the table) and results/retrieval_<split>_per_question.csv
Run:  uv run step3_eval_retrieval.py dev     (to choose the configuration)
      uv run step3_eval_retrieval.py test    (ONCE, at the end, with the chosen configuration)
      (the dense and hybrid retrievers embed each question: a few API calls, a fraction of a cent)
"""

import json
import math
import sys
from pathlib import Path

import pandas as pd

import retrieval
from tracer import summary

K = 5  # we score the top 5: what the agent's vector_search gives the model by default


# --- The 4 metrics, with their standard formulas -----------------------------------------
# ranked = doc ids, best first, each doc once (see to_doc_ranking). gold = the doc ids that answer.
# Mini example used below: ranked = [x, g1, g2, x, x], gold = [g1, g2].
def precision_at_k(ranked, gold, k=K):
    """Precision@k = (number of gold docs in the top k) / k  -> "how clean is the top k?".
    Example: 2 gold docs in the top 5 -> 2 / 5 = 0.4."""
    return len(set(ranked[:k]) & set(gold)) / k  # & = intersection of the two sets


def recall_at_k(ranked, gold, k=K):
    """Recall@k = (number of gold docs in the top k) / (total number of gold docs)  -> "did we find them all?".
    Example: both gold docs are in the top 5 -> 2 / 2 = 1.0. With 1 gold doc, recall@5 is 0 or 1."""
    return len(set(ranked[:k]) & set(gold)) / len(set(gold))


def mrr(ranked, gold):
    """Reciprocal rank = 1 / (rank of the FIRST gold doc), 0 if none -> "how high is the first good hit?".
    MRR = the mean of this value over all questions (computed later with .mean()).
    Example: first gold doc at rank 2 -> 1/2 = 0.5. Rank 1 -> 1.0, rank 4 -> 0.25.
    Not cut at 5: it looks at the whole ranking (up to 20 chunks, see RETRIEVERS)."""
    for i, doc in enumerate(ranked, start=1):  # i = rank, starting at 1 (not 0)
        if doc in gold:
            return 1.0 / i
    return 0.0  # no gold doc retrieved at all


def ndcg_at_k(ranked, gold, k=K):
    """nDCG@k = DCG / IDCG  -> "are the gold docs near the top?", between 0 and 1.

    DCG  = sum over the gold docs found in the top k of 1 / log2(rank + 1): rank 1 counts 1, rank 2 counts
           0.63, rank 3 counts 0.5... a hit lower in the list is worth less.
    IDCG = the DCG of the perfect ranking (all gold docs at the top) -> dividing by it gives 1.0 for perfect.
    Example: [x, g1, g2, x, x]: DCG = 1/log2(3) + 1/log2(4) = 0.631 + 0.5 = 1.131
             perfect [g1, g2, ...]: IDCG = 1/log2(2) + 1/log2(3) = 1 + 0.631 = 1.631  -> nDCG = 0.69."""
    dcg = sum(1.0 / math.log2(i + 1) for i, doc in enumerate(ranked[:k], start=1) if doc in gold)
    # min(len(gold), k): if there were 8 gold docs, a perfect top 5 could hold only 5 of them
    idcg = sum(1.0 / math.log2(i + 1) for i in range(1, min(len(gold), k) + 1))
    return dcg / idcg


# --- Checkpoint: a mini-case computed by hand ----------------------------------------------
# Runs at import: if a formula is wrong, the script stops before any API call.
assert precision_at_k(["x", "g1", "g2", "x", "x"], ["g1", "g2"]) == 0.4
assert mrr(["x", "g1", "g2", "x", "x"], ["g1", "g2"]) == 0.5
assert abs(ndcg_at_k(["x", "g1", "g2", "x", "x"], ["g1", "g2"]) - 0.69) < 0.005  # 0.693, see the docstring


def to_doc_ranking(chunk_ids: list[str]) -> list[str]:
    """Chunk ids -> doc ids, best first, each doc once (heic2507#c3 -> heic2507).

    Why? The golden set says which DOCUMENT answers, not which chunk. Three chunks of the same release
    must count as one hit, not three, otherwise precision would be inflated.
    Example: [heic2507#c3, heic2507#c0, heic2401#c2] -> [heic2507, heic2401]."""
    docs = []
    for cid in chunk_ids:
        doc = cid.split("#")[0]  # the part before "#" is the doc id
        if doc not in docs:  # keep only the first (= best) appearance of each doc
            docs.append(doc)
    return docs


# The 3 retrievers to compare (retrieval.py). Each one: question -> 20 chunk ids, best first.
# We ask for 20 chunks, not 5: after merging chunks of the same release we usually still have 5 distinct
# documents for the @5 metrics, and MRR can see a gold doc ranked below 5.
RETRIEVERS = {
    "BM25 (baseline)": lambda q: retrieval.bm25_search(q, 20),  # exact words
    "dense (FAISS)": lambda q: retrieval.dense_search(q, 20),  # meaning (embeddings, cosine)
    "hybrid (RRF)": lambda q: retrieval.hybrid_search(q, 20),  # both lists fused with Reciprocal Rank Fusion
}

if __name__ == "__main__":
    # sys.argv[1] = the word after the script name: "dev" or "test" (default: dev)
    split = sys.argv[1] if len(sys.argv) > 1 else "dev"
    golden = [json.loads(line) for line in Path(f"eval/golden_{split}.jsonl").read_text().splitlines()]
    # Keep only the questions answered by a press release. SIMBAD, calculation and unanswerable questions
    # have no gold document: there is no "right document" to find, so no retrieval score.
    golden = [g for g in golden if g.get("gold_docs")]
    print(f"{len(golden)} {split} questions with gold documents")

    rows, per_question = [], []  # rows = one line per configuration ; per_question = for error analysis
    for strategy in ["fixed", "paragraph", "document"]:
        # Rebuild the FAISS + BM25 indexes for this chunking (from the files of step 2, no API call)
        retrieval.load_index(strategy)
        for name, search in RETRIEVERS.items():
            scores = []  # one dict of metrics per question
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
                        # (the top 5 CHUNKS, as vector_search would send them; longer chunks = higher cost)
                        "context words@5": sum(len(retrieval.chunk(c)["text"].split()) for c in chunk_ids[:K]),
                    }
                )
                per_question.append(
                    {
                        "strategy": strategy,
                        "retriever": name,
                        "id": g["id"],
                        # rank of the first gold doc (1 = top), or None if it was not retrieved at all.
                        # next(generator, None) = the first value of the generator, or None if it is empty.
                        "first_gold_rank": next((i + 1 for i, d in enumerate(ranked) if d in g["gold_docs"]), None),
                    }
                )
            # The mean of each metric over the questions -> one line of the results table
            mean = pd.DataFrame(scores).mean()
            rows.append({"chunking": strategy, "retriever": name, **mean.round(3).to_dict()})
            print(f"  {strategy:>9} | {name:<16} | " + " | ".join(f"{k} {v:.3f}" for k, v in mean.items()))

    table = pd.DataFrame(rows)
    Path("results").mkdir(exist_ok=True)
    table.to_csv(f"results/retrieval_{split}.csv", index=False)
    pd.DataFrame(per_question).to_csv(f"results/retrieval_{split}_per_question.csv", index=False)
    print("\n" + table.to_markdown(index=False))  # the same table in Markdown, easy to read and to paste
    print("\nCost of the query embeddings:", summary())
