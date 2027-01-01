"""The golden set: questions with known evidence. It is the most valuable file in a RAG
project, because every other setting is tuned against it."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict


class Case(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str
    category: str
    question: str
    # Exact phrases from the documents. Judging by phrase and not by chunk id means that
    # the same set can score any chunking strategy.
    evidence: list[str] = []
    must_include: list[str] = []
    must_exclude: list[str] = []
    expect: Literal["answer", "refuse", "block", "any"] = "answer"


class CachePair(BaseModel):
    a: str
    b: str
    same: bool


def load_cases(path: Path) -> list[Case]:
    lines = path.read_text("utf-8").splitlines()
    return [Case.model_validate_json(line) for line in lines if line.strip()]


def load_pairs(path: Path) -> list[CachePair]:
    lines = path.read_text("utf-8").splitlines()
    return [CachePair.model_validate_json(line) for line in lines if line.strip()]
