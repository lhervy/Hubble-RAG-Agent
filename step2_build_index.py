"""
STEP 2 — Chunk the documents and embed the chunks (the OFFLINE path, paid once). Course link: lab 5.

Where this file sits in the pipeline:
    data/docs.jsonl (step 1)  ->  THIS FILE  ->  data/chunks_*.jsonl + data/vectors_*.npy  ->  retrieval.py

We compare 3 chunking strategies (session 5: "chunking is a design choice"):
  "fixed"      — fixed windows of 200 words with 50 words of overlap (exactly the lab 5 chunker)
  "paragraph"  — structure-aware: whole paragraphs grouped until ~200 words (never cuts a paragraph)
  "document"   — one chunk = one whole press release (the "no chunking" baseline)
step3_eval_retrieval.py scores the 3 on the dev questions; we chose "fixed" (see README, Results 1).

For each strategy we save:
  data/chunks_<strategy>.jsonl   the chunks: chunk_id, doc_id and text (title + date + chunk text)
  data/vectors_<strategy>.npy    one L2-normalised 1024-dim vector per chunk (mistral-embed), same order
The FAISS and BM25 indexes are rebuilt in memory from these files in retrieval.py (it takes < 1 s),
so we pay for the embeddings only once.

Every chunk starts with the title of its press release: a chunk alone ("it is 7000 light-years away")
does not say which object it talks about — the title gives that context to both BM25 and the embedding.

Run:  uv run step2_build_index.py      (~3 minutes, about $0.18 of embeddings; needs OPENROUTER_API_KEY in .env)
"""

import json
from pathlib import Path

import numpy as np
from tqdm import tqdm

from llm import embed  # one API call: a list of texts -> a list of 1024-dim vectors (with retries)
from tracer import summary  # totals of the calls made in this run: tokens, cost, latency

DATA = Path("data")
STRATEGIES = ["fixed", "paragraph", "document"]


def load_docs() -> list[dict]:
    """Read data/docs.jsonl (written by step 1): one JSON object per line -> a list of dicts."""
    return [json.loads(line) for line in (DATA / "docs.jsonl").open()]


# ---------------------------------------------------------------------------
# The 3 chunkers: a document text -> a list of chunk texts
# ---------------------------------------------------------------------------
def chunk_fixed(text: str, c: int = 200, o: int = 50) -> list[str]:
    """Lab 5 chunker: chunk i covers words[i*(c-o) : i*(c-o)+c].

    c = chunk size (200 words), o = overlap (50 words). Each new chunk starts c - o = 150 words later,
    so the last 50 words of a chunk are repeated at the start of the next one: a sentence cut at a
    border still appears whole in one of the two chunks.

    Worked case (lab 5 checkpoint, tested in __main__): L = 1000 words, c = 200, o = 50
        starts = 0, 150, 300, 450, 600, 750, 900  -> 7 chunks (1050 >= 1000 stops the loop)
        last chunk = words[900:1100] = words 900..999 = 100 words (Python slicing stops at the end).
    In general: number of chunks = ceil(L / (c - o)).
    Side effect: when the text ends inside an overlap (e.g. L = 200 -> 2 chunks), the last chunk only
    repeats the end of the previous one. Harmless: one slightly redundant chunk.
    """
    words = text.split()  # split on any whitespace (spaces, newlines): a list of words
    chunks, start = [], 0
    while start < len(words):
        chunks.append(" ".join(words[start : start + c]))  # the slice stops at the end if it is too short
        start += c - o  # step forward 150 words, not 200: this creates the 50-word overlap
    return chunks


def chunk_paragraph(text: str, target_words: int = 200) -> list[str]:
    """Structure-aware: add whole paragraphs to the current chunk until it reaches ~200 words.

    A chunk is closed as soon as it has >= 200 words, so it can be longer than 200 (a long paragraph
    is never cut), and the last chunk of a document can be short. No overlap is needed: we never cut
    inside a paragraph. Example: paragraphs of 120, 90, 60 words -> chunks of 210 and 60 words.
    """
    chunks, current = [], []
    for paragraph in text.split("\n\n"):  # step 1 joined the paragraphs with a blank line
        current.append(paragraph)
        if len(" ".join(current).split()) >= target_words:  # word count of the chunk being built
            chunks.append("\n\n".join(current))
            current = []  # start a new chunk
    if current:  # the leftover paragraphs (fewer than 200 words) become the last chunk
        chunks.append("\n\n".join(current))
    return chunks


def chunk_document(text: str, max_words: int = 3000) -> list[str]:
    """One chunk per document (cut at 3000 words to stay far below the 8k-token embedding limit).

    3000 words is roughly 4000 tokens (rule of thumb: ~1.3 tokens per English word).
    A text above the model's limit would be refused (or cut) by the embedding API.
    """
    return [" ".join(text.split()[:max_words])]


# The strategy name -> its function. build_chunks() picks the chunker with CHUNKERS[strategy].
CHUNKERS = {"fixed": chunk_fixed, "paragraph": chunk_paragraph, "document": chunk_document}


def build_chunks(docs: list[dict], strategy: str) -> list[dict]:
    """Cut every document with one strategy.

    Inputs: the documents of step 1 and a strategy name. Output: a list of chunk dicts
    {"chunk_id": "heic2507#c3", "doc_id": "heic2507", "text": "<title> (<date>)\\n<chunk text>"}.
    The doc_id is kept so that a hit can be cited as [heic2507] and evaluated at document level (step 3).
    """
    chunks = []
    for doc in docs:
        # j = position of the chunk inside its document: 0, 1, 2, ...
        for j, text in enumerate(CHUNKERS[strategy](doc["text"])):
            chunks.append(
                {
                    "chunk_id": f"{doc['doc_id']}#c{j}",  # e.g. heic2507#c3, unique over the corpus
                    "doc_id": doc["doc_id"],
                    # Title prefix: a chunk in the middle of a release may never name its object
                    # ("the cluster is 7000 light-years away"). With a first line like
                    # "Ghostly Cat’s Head Nebula lurks within sight of Hubble and Webb (2026-10-29)",
                    # both BM25 (exact words) and the embedding (meaning) know what it is about.
                    "text": f"{doc['title']} ({doc['date']})\n{text}",
                }
            )
    return chunks


def embed_texts(texts: list, batch_size: int = 32) -> np.ndarray:
    """Lab 5: batched, then L2-normalised so that inner product == cosine.

    Input: a list of N texts. Output: a numpy matrix N x 1024 (float32), one unit-length row per text.
    Batches of 32: one API call per 32 texts instead of one per text (much faster), while each
    request stays small.
    """
    vectors = []
    # i = 0, 32, 64, ... ; leave=False removes the progress bar when it is finished
    for i in tqdm(range(0, len(texts), batch_size), desc="embed", leave=False):
        vectors.extend(embed(texts[i : i + batch_size]))  # extend: add the 32 vectors one by one to the list
    m = np.array(vectors, dtype="float32")  # FAISS works with float32 matrices
    # L2 normalisation: divide each row by its length ||v||, so every vector has length 1.
    # Example: [3, 4] has length 5 -> [0.6, 0.8]. For unit vectors, a . b = cos(a, b), so the FAISS
    # inner-product index (IndexFlatIP in retrieval.py) ranks by cosine similarity.
    # axis=1 = one length per row; keepdims=True keeps the shape (N, 1) so the division works row by row.
    return m / np.linalg.norm(m, axis=1, keepdims=True)


if __name__ == "__main__":
    # --- Checkpoint: the lab 5 worked case (L=1000, c=200, o=50 -> 7 chunks) ---
    # A fake text of 1000 different words "w0 w1 ... w999". If the chunker is wrong, we stop here,
    # BEFORE paying for any embedding.
    toy = " ".join(f"w{i}" for i in range(1000))
    assert len(chunk_fixed(toy)) == 7 and len(chunk_fixed(toy)[-1].split()) == 100

    docs = load_docs()
    print(f"{len(docs)} documents")
    for strategy in STRATEGIES:
        chunks = build_chunks(docs, strategy)
        # Size statistics (in words, title included): we compare them between strategies
        words = [len(c["text"].split()) for c in chunks]
        print(
            f"{strategy:>9}: {len(chunks)} chunks, words per chunk: "
            f"min {min(words)}, mean {sum(words) / len(words):.0f}, max {max(words)}"
        )

        vectors = embed_texts([c["text"] for c in chunks])  # the paid part (API calls)
        # Safety check: exactly one 1024-dim vector per chunk (row i of the matrix = chunk i of the file)
        assert vectors.shape == (len(chunks), 1024)

        # Save the chunks (one JSON line each) and the vectors in the SAME order: retrieval.py
        # relies on "row i of vectors_<strategy>.npy = line i of chunks_<strategy>.jsonl".
        with (DATA / f"chunks_{strategy}.jsonl").open("w") as f:
            for c in chunks:
                f.write(json.dumps(c, ensure_ascii=False) + "\n")
        np.save(DATA / f"vectors_{strategy}.npy", vectors)

    print("Offline cost:", summary())  # tokens and dollars spent on the embeddings
