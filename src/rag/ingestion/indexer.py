"""Keep the vector store in step with the corpus folder, touching only what changed."""

from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass
from pathlib import Path

from rag.config import Chunking
from rag.embeddings.service import EmbeddingService
from rag.ingestion.chunking import Count, chunk_document
from rag.ingestion.loader import load_corpus
from rag.retrieval.store import ChunkStore


@dataclass
class IngestReport:
    documents: int = 0
    indexed: int = 0
    unchanged: int = 0
    removed: int = 0
    chunks_written: int = 0
    corpus_version: str = ""

    def as_dict(self) -> dict:
        return asdict(self)


class Indexer:
    def __init__(
        self, store: ChunkStore, embeddings: EmbeddingService, chunking: Chunking, count: Count
    ):
        self.store = store
        self.embeddings = embeddings
        self.chunking = chunking
        self.count = count

    async def sync(self, root: Path) -> IngestReport:
        await self.store.ensure()
        documents = load_corpus(root)
        known = await self.store.document_hashes()
        report = IngestReport(documents=len(documents))

        # The chunking settings are part of the hash: changing them re-indexes everything.
        salt = self.chunking.model_dump_json()
        hashes = {
            d.doc_id: hashlib.sha256(f"{salt}|{d.title}|{d.text}".encode()).hexdigest()
            for d in documents
        }
        for doc in documents:
            if known.get(doc.doc_id) == hashes[doc.doc_id]:
                report.unchanged += 1
                continue
            chunks = await chunk_document(
                doc, self.chunking, self.count, self.embeddings.embed_documents
            )
            vectors = await self.embeddings.embed_documents([c.embed_text for c in chunks])
            # Write the new chunks before removing the old ones: a search in between may
            # see both, but never an empty document.
            await self.store.upsert(chunks, vectors, hashes[doc.doc_id])
            await self.store.delete_stale(doc.doc_id, {c.chunk_id for c in chunks})
            report.indexed += 1
            report.chunks_written += len(chunks)

        for doc_id in known.keys() - hashes.keys():
            await self.store.delete_stale(doc_id, set())
            report.removed += 1

        version = hashlib.sha256("".join(sorted(hashes.values())).encode()).hexdigest()[:16]
        await self.store.set_version(version)
        report.corpus_version = version
        return report
