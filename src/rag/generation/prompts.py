"""Load prompt files and build the messages."""

from __future__ import annotations

import html
import secrets
from dataclasses import dataclass
from pathlib import Path

import yaml

from rag.types import Hit


@dataclass(frozen=True)
class Prompts:
    version: str
    refusal: str
    canary: str
    rewrite: str
    rerank: str
    judge: str
    _system: str
    _user: str

    @classmethod
    def load(cls, folder: Path) -> Prompts:
        answer = yaml.safe_load((folder / "answer.yaml").read_text("utf-8"))
        utility = yaml.safe_load((folder / "utility.yaml").read_text("utf-8"))
        return cls(
            version=f"{answer['version']}+{utility['version']}",
            refusal=answer["refusal"].strip(),
            # Random for each process. If it ever shows up in an answer, the system prompt leaked.
            canary=f"cnry{secrets.token_hex(8)}",
            rewrite=utility["rewrite"],
            rerank=utility["rerank"],
            judge=utility["judge"],
            _system=answer["system"],
            _user=answer["user"],
        )

    def system(self) -> str:
        return self._system.format(refusal=self.refusal, canary=self.canary)

    def user(self, question: str, hits: list[Hit]) -> str:
        # Escaping stops text from closing its own tag and posing as a prompt section.
        sources = "\n\n".join(
            f'<source id="{i}" document="{html.escape(h.chunk.title)}" '
            f'section="{html.escape(h.chunk.section)}">\n{_escape(h.chunk.text)}\n</source>'
            for i, h in enumerate(hits, 1)
        )
        return self._user.format(sources=sources, question=_escape(question))

    def is_refusal(self, answer: str) -> bool:
        plain = answer.replace("\N{RIGHT SINGLE QUOTATION MARK}", "'").strip()
        return plain.startswith(self.refusal.rstrip("."))


def _escape(text: str) -> str:
    return text.replace("<", "&lt;").replace(">", "&gt;")
