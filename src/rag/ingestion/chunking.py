"""Four ways to cut a document into chunks. Compare them in the Chunking tab of the UI.

fixed      every N tokens, wherever that lands. The baseline.
recursive  the largest natural unit that fits: paragraph, then line, sentence, word.
markdown   one chunk per section, and recursive inside sections that are too long.
semantic   sentences are embedded, and a cut is made where the topic shifts.
"""

from __future__ import annotations

import re
import uuid
from collections.abc import Awaitable, Callable

import numpy as np

from rag.config import Chunking
from rag.text import sentences
from rag.types import Chunk, Document

Count = Callable[[str], int]
Embed = Callable[[list[str]], Awaitable[list[list[float]]]]
Piece = tuple[str, str]  # (section, text)

_HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*#*$")
_SEPARATORS = ("\n\n", "\n", r"(?<=[.!?])\s+", r"\s+")


def _pack(units: list[str], joiner: str, limit: int, overlap: int, count: Count) -> list[str]:
    """Fill chunks greedily, and start each new chunk with the tail of the one before."""
    chunks: list[str] = []
    current: list[str] = []
    for unit in units:
        if current and count(joiner.join([*current, unit])) > limit:
            chunks.append(joiner.join(current))
            tail: list[str] = []
            for previous in reversed(current):
                if count(joiner.join([previous, *tail])) > overlap:
                    break
                tail.insert(0, previous)
            # The overlap is dropped if it would push the new chunk over the limit.
            current = tail if count(joiner.join([*tail, unit])) <= limit else []
        current.append(unit)
    if current:
        chunks.append(joiner.join(current))
    return chunks


def fixed(text: str, limit: int, overlap: int, count: Count) -> list[str]:
    return _pack(text.split(), " ", limit, overlap, count)


def recursive(text: str, limit: int, overlap: int, count: Count, level: int = 0) -> list[str]:
    text = text.strip()
    if not text:
        return []
    if count(text) <= limit or level == len(_SEPARATORS):
        return [text]
    separator = _SEPARATORS[level]
    joiner = separator if level < 2 else " "
    out: list[str] = []
    small: list[str] = []
    for part in (p for p in re.split(separator, text) if p.strip()):
        if count(part) <= limit:
            small.append(part)
            continue
        # Too big even alone: flush what we have, then cut this part at the next level down.
        out += _pack(small, joiner, limit, overlap, count)
        small = []
        out += recursive(part, limit, overlap, count, level + 1)
    return out + _pack(small, joiner, limit, overlap, count)


def split_sections(text: str) -> list[Piece]:
    """Split at headings, and keep the path, such as "Refunds > Annual plans"."""
    pieces: list[Piece] = []
    path: list[tuple[int, str]] = []
    body: list[str] = []
    in_code = False

    def flush() -> None:
        content = "\n".join(body).strip()
        if content:
            pieces.append((" > ".join(name for _, name in path), content))
        body.clear()

    for line in text.splitlines():
        if line.lstrip().startswith("```"):
            in_code = not in_code
        heading = None if in_code else _HEADING.match(line)
        if heading:
            flush()
            level = len(heading.group(1))
            path = [p for p in path if p[0] < level] + [(level, heading.group(2))]
        else:
            body.append(line)
    flush()
    return pieces


async def semantic(
    text: str, limit: int, percentile: float, count: Count, embed: Embed
) -> list[str]:
    units = [s for s in sentences(text) if not _HEADING.match(s)]
    if len(units) < 3:
        return recursive(" ".join(units), limit, 0, count)
    vectors = np.array(await embed(units))
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    distance = 1 - np.sum(vectors[:-1] * vectors[1:], axis=1)
    cutoff = np.percentile(distance, percentile)
    groups: list[list[str]] = [[units[0]]]
    for unit, gap in zip(units[1:], distance, strict=True):
        if gap > cutoff:
            groups.append([unit])
        else:
            groups[-1].append(unit)
    return [c for group in groups for c in recursive(" ".join(group), limit, 0, count)]


async def chunk_document(doc: Document, cfg: Chunking, count: Count, embed: Embed) -> list[Chunk]:
    limit, overlap = cfg.max_tokens, cfg.overlap_tokens
    pieces: list[Piece]
    if cfg.strategy == "fixed":
        pieces = [("", t) for t in fixed(doc.text, limit, overlap, count)]
    elif cfg.strategy == "recursive":
        pieces = [("", t) for t in recursive(doc.text, limit, overlap, count)]
    elif cfg.strategy == "semantic":
        found = await semantic(doc.text, limit, cfg.semantic_percentile, count, embed)
        pieces = [("", t) for t in found]
    else:
        pieces = [
            (section, text)
            for section, body in split_sections(doc.text)
            for text in recursive(body, limit, 0, count)
        ]

    chunks = []
    for position, (section, text) in enumerate(pieces):
        header = (
            section
            if section.startswith(doc.title)
            else " > ".join(part for part in (doc.title, section) if part)
        )
        embed_text = f"{header}\n{text}" if cfg.contextual_header else text
        # The id depends on the content, so indexing the same file twice changes nothing.
        chunk_id = str(uuid.uuid5(uuid.NAMESPACE_URL, f"{doc.doc_id}|{position}|{embed_text}"))
        chunks.append(
            Chunk(chunk_id, doc.doc_id, doc.title, section, text, position, count(text), embed_text)
        )
    return chunks
