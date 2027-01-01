"""Read .md, .txt and .pdf files into Documents."""

from __future__ import annotations

from pathlib import Path

import yaml
from pypdf import PdfReader

from rag.types import Document

SUFFIXES = {".md", ".txt", ".pdf"}


def _front_matter(raw: str) -> tuple[dict, str]:
    if raw.startswith("---\n"):
        head, sep, body = raw[4:].partition("\n---\n")
        if sep:
            meta = yaml.safe_load(head)
            return (meta if isinstance(meta, dict) else {}), body
    return {}, raw


def load_document(path: Path, root: Path) -> Document:
    meta: dict = {}
    if path.suffix == ".pdf":
        pages = [page.extract_text() or "" for page in PdfReader(path).pages]
        text = "\n\n".join(pages)
    else:
        raw = path.read_text("utf-8", errors="replace").replace("\r\n", "\n")
        meta, text = _front_matter(raw)
    title = str(meta.get("title") or path.stem.replace("-", " ").replace("_", " ").title())
    doc_id = path.relative_to(root).as_posix()
    return Document(doc_id, title, text.strip(), str(meta.get("updated", "")))


def load_corpus(root: Path) -> list[Document]:
    if not root.is_dir():
        raise FileNotFoundError(f"corpus folder not found: {root}")
    paths = sorted(p for p in root.rglob("*") if p.is_file() and p.suffix in SUFFIXES)
    return [doc for doc in (load_document(p, root) for p in paths) if doc.text]
