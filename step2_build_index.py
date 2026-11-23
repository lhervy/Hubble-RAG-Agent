"""
STEP 2 — Chunk the documents and embed the chunks (the OFFLINE path, paid once).

We compare 3 chunking strategies (session 5: "chunking is a design choice"):
  "fixed"      — fixed windows of 200 words with 50 words of overlap (exactly the lab 5 chunker)
  "paragraph"  — structure-aware: paragraphs grouped until ~200 words (never cuts a sentence)
  "document"   — one chunk = one whole press release (the "no chunking" baseline)

For each strategy we save:
  data/chunks_<strategy>.jsonl   the chunks (text + the metadata of their document)
  data/vectors_<strategy>.npy    one L2-normalised 1024-dim vector per chunk (mistral-embed)
The FAISS and BM25 indexes are rebuilt in memory from these files in retrieval.py (it takes < 1 s).

Every chunk starts with the title of its press release: a chunk alone ("it is 7000 light-years away")
does not say which object it talks about — the title gives that context to both BM25 and the embedding.

Run:  python step2_build_index.py      (~3 minutes, ~$0.15 of embeddings)
"""

import json
from pathlib import Path

import numpy as np
from tqdm import tqdm

from llm import embed
from tracer import summary

DATA = Path("data")
STRATEGIES = ["fixed", "paragraph", "document"]


def load_docs() -> list[dict]:
    return [json.loads(line) for line in (DATA / "docs.jsonl").open()]


# ---------------------------------------------------------------------------
# The 3 chunkers: a document text -> a list of chunk texts
# ---------------------------------------------------------------------------
def chunk_fixed(text: str, c: int = 200, o: int = 50) -> list[str]:
    """Lab 5 chunker: chunk i covers words[i*(c-o) : i*(c-o)+c]."""
    words = text.split()
    chunks, start = [], 0
    while start < len(words):
        chunks.append(" ".join(words[start : start + c]))
        start += c - o
    return chunks


def chunk_paragraph(text: str, target_words: int = 200) -> list[str]:
    """Structure-aware: add whole paragraphs to the current chunk until it reaches ~200 words."""
    chunks, current = [], []
    for paragraph in text.split("\n\n"):
        current.append(paragraph)
        if len(" ".join(current).split()) >= target_words:
            chunks.append("\n\n".join(current))
            current = []
    if current:
        chunks.append("\n\n".join(current))
    return chunks


def chunk_document(text: str, max_words: int = 3000) -> list[str]:
    """One chunk per document (cut at 3000 words to stay far below the 8k-token embedding limit)."""
    return [" ".join(text.split()[:max_words])]


CHUNKERS = {"fixed": chunk_fixed, "paragraph": chunk_paragraph, "document": chunk_document}


def build_chunks(docs: list[dict], strategy: str) -> list[dict]:
    chunks = []
    for doc in docs:
        for j, text in enumerate(CHUNKERS[strategy](doc["text"])):
            chunks.append(
                {
                    "chunk_id": f"{doc['doc_id']}#c{j}",  # e.g. heic2507#c3
                    "doc_id": doc["doc_id"],
                    "text": f"{doc['title']} ({doc['date']})\n{text}",
                }
            )
    return chunks


def embed_texts(texts: list, batch_size: int = 32) -> np.ndarray:
    """Lab 5: batched, then L2-normalised so that inner product == cosine."""
    vectors = []
    for i in tqdm(range(0, len(texts), batch_size), desc="embed", leave=False):
        vectors.extend(embed(texts[i : i + batch_size]))
    m = np.array(vectors, dtype="float32")
    return m / np.linalg.norm(m, axis=1, keepdims=True)


if __name__ == "__main__":
    # --- Checkpoint: the lab 5 worked case (L=1000, c=200, o=50 -> 7 chunks) ---
    toy = " ".join(f"w{i}" for i in range(1000))
    assert len(chunk_fixed(toy)) == 7 and len(chunk_fixed(toy)[-1].split()) == 100

    docs = load_docs()
    print(f"{len(docs)} documents")
    for strategy in STRATEGIES:
        chunks = build_chunks(docs, strategy)
        words = [len(c["text"].split()) for c in chunks]
        print(
            f"{strategy:>9}: {len(chunks)} chunks, words per chunk: "
            f"min {min(words)}, mean {sum(words) / len(words):.0f}, max {max(words)}"
        )

        vectors = embed_texts([c["text"] for c in chunks])
        assert vectors.shape == (len(chunks), 1024)

        with (DATA / f"chunks_{strategy}.jsonl").open("w") as f:
            for c in chunks:
                f.write(json.dumps(c, ensure_ascii=False) + "\n")
        np.save(DATA / f"vectors_{strategy}.npy", vectors)

    print("Offline cost:", summary())
