"""Markdown-aware chunking.

Voice answers need small, self-contained chunks: one policy or one FAQ answer each.
We split on headings first (each section keeps its heading as context), then pack
paragraphs up to `max_chars`, so a chunk never cuts a sentence in half.
"""

import re
from dataclasses import dataclass

_HEADING = re.compile(r"^(#{1,6})\s+(.*)$")


@dataclass(frozen=True)
class Chunk:
    ordinal: int
    heading: str
    text: str  # heading-prefixed text that gets embedded and indexed


def _sections(markdown: str) -> list[tuple[str, str]]:
    sections: list[tuple[str, list[str]]] = [("", [])]
    for line in markdown.splitlines():
        if m := _HEADING.match(line.strip()):
            sections.append((m.group(2).strip(), []))
        else:
            sections[-1][1].append(line)
    return [(h, "\n".join(body).strip()) for h, body in sections if "\n".join(body).strip()]


def _paragraphs(body: str) -> list[str]:
    return [p.strip() for p in re.split(r"\n\s*\n", body) if p.strip()]


def chunk_markdown(markdown: str, *, max_chars: int = 600) -> list[Chunk]:
    chunks: list[Chunk] = []
    for heading, body in _sections(markdown):
        buf: list[str] = []
        size = 0
        for para in _paragraphs(body):
            if buf and size + len(para) > max_chars:
                chunks.append(_make(len(chunks), heading, buf))
                buf, size = [], 0
            buf.append(para)
            size += len(para)
        if buf:
            chunks.append(_make(len(chunks), heading, buf))
    return chunks


def _make(ordinal: int, heading: str, paras: list[str]) -> Chunk:
    body = "\n\n".join(paras)
    return Chunk(ordinal=ordinal, heading=heading, text=f"{heading}\n{body}" if heading else body)
