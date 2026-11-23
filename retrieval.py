"""
RETRIEVAL — the ONLINE path (same functions as lab 5).

  dense_search(query, k)   embed the query, FAISS inner product (= cosine), top-k chunk ids
  bm25_search(query, k)    BM25 over the chunk words, top-k chunk ids  (exact names: "NGC 4449")
  hybrid_search(query, k)  both lists fused with Reciprocal Rank Fusion (k=60)

The index is loaded once, for the chunking strategy chosen in INDEX["strategy"].
Switch with load_index("paragraph").
"""

import json
import re
from collections import Counter
from pathlib import Path

import faiss
import numpy as np
from rank_bm25 import BM25Okapi

from llm import EMBED_DIM, embed

DATA = Path("data")
DEFAULT_STRATEGY = "fixed"  # chosen on dev: same MRR as paragraph (0.971), 20% fewer words per search
INDEX = {}  # filled by load_index()

DOCS = {}  # doc_id -> the full document (title, date, text, metadata)
for line in (DATA / "docs.jsonl").open():
    d = json.loads(line)
    DOCS[d["doc_id"]] = d


def tokenize(text: str) -> list[str]:
    """BM25 tokens. 'NGC 4449' -> ['ngc', '4449'] ; 'M30' -> ['m30']."""
    return re.findall(r"[a-z0-9]+", text.lower())


def load_index(strategy: str = DEFAULT_STRATEGY) -> None:
    """Read the chunks + vectors of one strategy and build the FAISS and BM25 indexes in RAM."""
    chunks = [json.loads(line) for line in (DATA / f"chunks_{strategy}.jsonl").open()]
    vectors = np.load(DATA / f"vectors_{strategy}.npy")
    faiss_index = faiss.IndexFlatIP(EMBED_DIM)  # exact inner product == cosine on unit vectors
    faiss_index.add(vectors)
    INDEX.update(
        strategy=strategy,
        chunks=chunks,
        by_id={c["chunk_id"]: c for c in chunks},
        faiss=faiss_index,
        bm25=BM25Okapi([tokenize(c["text"]) for c in chunks], k1=1.5, b=0.75),
    )


def ensure_index() -> None:
    """Load the default index the first time we need it (so importing this file is instant)."""
    if not INDEX:
        load_index()


def dense_search(query: str, k: int = 20) -> list[str]:
    """The dense leg: meaning, survives paraphrase."""
    ensure_index()
    q = np.array(embed([query]), dtype="float32")
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    _, ids = INDEX["faiss"].search(q, k)
    return [INDEX["chunks"][i]["chunk_id"] for i in ids[0] if i >= 0]


def bm25_search(query: str, k: int = 20) -> list[str]:
    """The lexical leg: exact words, rare identifiers."""
    ensure_index()
    scores = INDEX["bm25"].get_scores(tokenize(query))
    ranked = sorted(range(len(scores)), key=lambda i: -scores[i])[:k]
    return [INDEX["chunks"][i]["chunk_id"] for i in ranked if scores[i] > 0]


def rrf_fuse(*ranked_lists: list[str], k: int = 60) -> list[str]:
    """Reciprocal Rank Fusion (lab 5): score = sum of 1 / (k + rank) over the lists."""
    scores = Counter()
    for lst in ranked_lists:
        for rank, cid in enumerate(lst, start=1):
            scores[cid] += 1.0 / (k + rank)
    return [cid for cid, _ in scores.most_common()]


def hybrid_search(query: str, k: int = 5) -> list[str]:
    """Retrieve wide with both legs (20 each), fuse, keep the top k."""
    return rrf_fuse(bm25_search(query, 20), dense_search(query, 20))[:k]


def chunk(chunk_id: str) -> dict:
    ensure_index()
    return INDEX["by_id"][chunk_id]
