"""
RETRIEVAL — the ONLINE path of the RAG: given a question, find the best chunks (FAISS, BM25, RRF).

Where it sits in the pipeline:
  OFFLINE  step2_build_index.py wrote data/chunks_<strategy>.jsonl (the chunk texts) and
           data/vectors_<strategy>.npy (one L2-normalised 1024-dim mistral-embed vector per chunk).
  ONLINE   this file loads them, builds two search indexes in RAM, and answers searches.
           tools.py calls it (vector_search -> hybrid_search, keyword_search -> bm25_search,
           get_document / metadata_filter -> DOCS). step3_eval_retrieval.py scores it (P@5, MRR, nDCG).

  dense_search(query, k)   embed the query, FAISS inner product (= cosine), top-k chunk ids
  bm25_search(query, k)    BM25 over the chunk words, top-k chunk ids  (exact names: "NGC 4449")
  hybrid_search(query, k)  both lists fused with Reciprocal Rank Fusion (k=60)
  chunk(chunk_id)          the chunk dict {chunk_id, doc_id, text} behind an id

Input: a question (string). Output: a list of chunk ids, best first
(e.g. ["heic2614#c0", ...] = chunk 0 of the press release heic2614).

The index is loaded once, for the chunking strategy chosen in INDEX["strategy"].
Switch with load_index("paragraph").
Not run directly: it is imported (by tools.py, the eval scripts, demo_server.py).
Paths are relative ("data/"), so run the scripts from the project folder.
"""

import json
import re
from collections import Counter
from pathlib import Path

import faiss
import numpy as np
from rank_bm25 import BM25Okapi

from llm import EMBED_DIM, embed  # embed() turns texts into vectors (needs the API key, see llm.py)

DATA = Path("data")  # relative to the folder we run from (the project folder)
DEFAULT_STRATEGY = "fixed"  # chosen on dev: same MRR as paragraph (0.971), 20% fewer words per search
INDEX = {}  # filled by load_index(); empty dict = "not loaded yet" (see ensure_index)

# The full documents are small (497 press releases), so we read them at import time.
# docs.jsonl = one JSON object per line (JSON Lines), written by step1_scrape.py.
DOCS = {}  # doc_id -> the full document (title, date, text, metadata)
for line in (DATA / "docs.jsonl").open():
    d = json.loads(line)
    DOCS[d["doc_id"]] = d


def tokenize(text: str) -> list[str]:
    """Cut a text into BM25 tokens: lower case, keep only runs of letters and digits.

    'NGC 4449' -> ['ngc', '4449'] ; 'M30' -> ['m30'] ; "Hubble's" -> ['hubble', 's'].
    The SAME function is used for the chunks (index time) and for the query (search time):
    if they were cut differently, the words would never match.
    """
    # [a-z0-9]+ = one or more letters/digits in a row; punctuation and spaces are separators
    return re.findall(r"[a-z0-9]+", text.lower())


def load_index(strategy: str = DEFAULT_STRATEGY) -> None:
    """Read the chunks + vectors of one strategy and build the FAISS and BM25 indexes in RAM.

    Input: strategy = "fixed", "paragraph" or "document" (the 3 chunkings compared in step 3).
    Output: nothing; the global INDEX dict is filled, so every search function can use it.
    """
    # 1. the chunk texts, in the same order as the rows of the vector matrix (row i = chunk i)
    chunks = [json.loads(line) for line in (DATA / f"chunks_{strategy}.jsonl").open()]
    # 2. the pre-computed vectors: a float32 matrix of shape (number of chunks, 1024)
    vectors = np.load(DATA / f"vectors_{strategy}.npy")
    # 3. dense index. IndexFlatIP = "flat" (exact: compares the query with EVERY vector, no approximation)
    #    + "IP" (score = inner product). The vectors were L2-normalised in step 2 (length 1), and for
    #    vectors of length 1, inner product = cosine similarity. ~500 docs -> exact search is fast enough.
    faiss_index = faiss.IndexFlatIP(EMBED_DIM)  # exact inner product == cosine on unit vectors
    faiss_index.add(vectors)  # FAISS gives vector i the id i -> we map it back with chunks[i]
    # 4. store everything in the global INDEX
    INDEX.update(
        strategy=strategy,
        chunks=chunks,
        by_id={c["chunk_id"]: c for c in chunks},  # chunk_id -> chunk, for chunk() below
        faiss=faiss_index,
        # BM25 (lexical index): rewards query words that are rare in the corpus (IDF) and frequent in the chunk.
        #   k1=1.5: how fast repeating a word stops adding score (saturation: 10 times is not 10x better).
        #   b=0.75: how much long chunks are penalised (0 = no length normalisation, 1 = full).
        #   These are the classic values (and the rank_bm25 defaults), written here to be explicit.
        bm25=BM25Okapi([tokenize(c["text"]) for c in chunks], k1=1.5, b=0.75),
    )


def ensure_index() -> None:
    """Load the default index the first time we need it (lazy loading).

    Why: importing this file stays instant (tests, scripts that only need DOCS do not pay for
    FAISS + BM25). An empty INDEX dict means "not loaded yet"; after load_index() it is not empty,
    so the next calls do nothing.
    """
    if not INDEX:
        load_index()


def dense_search(query: str, k: int = 20) -> list[str]:
    """The dense leg: search by MEANING (survives paraphrase: "star nursery" finds "star-forming region").

    Input: the question, k = how many results. Output: up to k chunk ids, most similar first.
    Costs one embedding API call (traced in llm.py).
    """
    ensure_index()
    # embed the query with the SAME model as the chunks; FAISS wants a float32 matrix, here of shape (1, 1024)
    q = np.array(embed([query]), dtype="float32")
    # normalise the query to length 1 too: then inner product = cosine (like the chunk vectors)
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    # search returns (scores, ids), each of shape (1, k): one row per query. We only need the ids.
    _, ids = INDEX["faiss"].search(q, k)
    # ids[0] = the row of our single query; FAISS fills missing results with -1 (if k > number of chunks)
    return [INDEX["chunks"][i]["chunk_id"] for i in ids[0] if i >= 0]


def bm25_search(query: str, k: int = 20) -> list[str]:
    """The lexical leg: search by EXACT words (rare identifiers like "NGC 4449", "LTT 1445Ac").

    Input: the question, k = how many results. Output: up to k chunk ids, best BM25 score first.
    No API call: pure local computation.
    """
    ensure_index()
    # one BM25 score per chunk (a list as long as the corpus), for the tokens of the query
    scores = INDEX["bm25"].get_scores(tokenize(query))
    # chunk positions sorted by score, highest first (the minus sign = descending), keep the first k
    ranked = sorted(range(len(scores)), key=lambda i: -scores[i])[:k]
    # score 0 = the chunk shares no word with the query: drop it (it is not a real match)
    return [INDEX["chunks"][i]["chunk_id"] for i in ranked if scores[i] > 0]


def rrf_fuse(*ranked_lists: list[str], k: int = 60) -> list[str]:
    """Reciprocal Rank Fusion: score = sum of 1 / (k + rank) over the lists.

    Input: any number of ranked lists of chunk ids (best first). Output: one fused list, best first.
    Why ranks and not scores: BM25 scores (e.g. 12.3) and cosines (e.g. 0.82) are on different
    scales, so we cannot add them. Ranks are comparable.
    k = 60 (the value of the original RRF paper): it flattens the curve, so being 1st instead of
    2nd matters little, and a chunk found by BOTH legs beats a chunk found by one leg only.
    Example: rank 1 in BM25 + rank 3 in dense -> 1/61 + 1/63 = 0.0323 ;
             rank 1 in BM25 only               -> 1/61        = 0.0164.
    """
    scores = Counter()  # chunk_id -> fused score (a Counter starts every key at 0)
    for lst in ranked_lists:
        for rank, cid in enumerate(lst, start=1):  # ranks start at 1, as in the formula
            scores[cid] += 1.0 / (k + rank)
    # most_common() = all ids sorted by score, highest first (ties keep the order they were first seen)
    return [cid for cid, _ in scores.most_common()]


def hybrid_search(query: str, k: int = 5) -> list[str]:
    """Retrieve wide with both legs (20 each), fuse, keep the top k.

    This is what the agent's vector_search tool uses: on our dev set the hybrid was the best or
    tied-best retriever (README, section 1). Dense alone misses exact names; BM25 alone misses paraphrases.
    """
    return rrf_fuse(bm25_search(query, 20), dense_search(query, 20))[:k]


def chunk(chunk_id: str) -> dict:
    """The full chunk dict {chunk_id, doc_id, text} behind a chunk id: the searches only return ids.

    Used by tools.py to turn the ids into the text shown to the agent. Raises KeyError for an unknown id.
    """
    ensure_index()
    return INDEX["by_id"][chunk_id]
