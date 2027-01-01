"""BM25 as a sparse vector. Exact words matter for codes and names that embeddings blur.

The BM25 score of a document is a sum over the query's words of IDF * TF part. The TF part
depends only on the document, so it is computed here and stored. IDF depends on the whole
collection, so Qdrant computes it at query time (Modifier.IDF), always up to date.
"""

from __future__ import annotations

import zlib
from collections import Counter

from qdrant_client.models import SparseVector

from rag.text import terms

K1 = 1.2  # how fast repeating a word stops helping
B = 0.75  # how strongly long chunks are penalised
AVERAGE_LENGTH = 50  # typical number of non-stop words in a chunk


def _vector(weights: dict[str, float]) -> SparseVector:
    merged: dict[int, float] = {}
    for term, weight in weights.items():
        index = zlib.crc32(term.encode())
        merged[index] = merged.get(index, 0.0) + weight
    return SparseVector(indices=list(merged), values=list(merged.values()))


def encode_document(text: str) -> SparseVector:
    counts = Counter(terms(text))
    length = sum(counts.values())
    norm = K1 * (1 - B + B * length / AVERAGE_LENGTH)
    return _vector({t: n * (K1 + 1) / (n + norm) for t, n in counts.items()})


def encode_query(text: str) -> SparseVector:
    return _vector(dict.fromkeys(terms(text), 1.0))
