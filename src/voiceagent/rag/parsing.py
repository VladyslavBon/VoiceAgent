"""Document -> markdown. Everything downstream (chunking, embeddings) works on markdown,
so each format only needs a parser that keeps structure (headings, tables) and drops
noise (menus, cookie banners, page footers).

Two parsers per format, to compare what "parsing" decides:
- PDF: pypdf extracts the text layer in reading order (tables become loose words);
  pymupdf4llm reconstructs layout as markdown (tables stay tables). Note: PyMuPDF is
  AGPL-licensed; a commercial product would need a licence or another parser.
- HTML: BeautifulSoup get_text() keeps everything on the page; trafilatura extracts
  the main content (boilerplate removal) and outputs markdown with headings.
"""

import re
from collections.abc import Callable
from pathlib import Path

Parser = Callable[[Path], str]
# Page furniture: "Page 1 of 3 - Aurora Beauty Salon - site". Neither PDF parser drops it,
# and as a chunk of its own it matches any question that names the salon (seen in evals:
# "parking near Aurora Beauty Salon" retrieved the footer instead of the parking text).
_PAGE_FOOTER = re.compile(r"^\W*page \d+( of \d+)?\b.*$", re.IGNORECASE | re.MULTILINE)


def _drop_page_furniture(text: str) -> str:
    return _PAGE_FOOTER.sub("", text)


def pdf_pypdf(path: Path) -> str:
    from pypdf import PdfReader

    pages = (page.extract_text() or "" for page in PdfReader(path).pages)
    return _drop_page_furniture("\n\n".join(pages))


def pdf_pymupdf4llm(path: Path) -> str:
    import pymupdf4llm

    md = str(pymupdf4llm.to_markdown(str(path), show_progress=False))
    return _drop_page_furniture(md.replace("**", ""))  # bold carries no meaning here


def html_bs4(path: Path) -> str:
    from bs4 import BeautifulSoup

    soup = BeautifulSoup(path.read_text("utf-8"), "html.parser")
    for tag in soup(["script", "style"]):
        tag.decompose()
    return soup.get_text("\n", strip=True)


def html_trafilatura(path: Path) -> str:
    import trafilatura

    text = trafilatura.extract(
        path.read_text("utf-8"), output_format="markdown", include_formatting=True
    )
    return text or ""


def markdown(path: Path) -> str:
    return path.read_text("utf-8")


PARSERS: dict[str, dict[str, Parser]] = {
    ".pdf": {"pypdf": pdf_pypdf, "pymupdf4llm": pdf_pymupdf4llm},
    ".html": {"bs4": html_bs4, "trafilatura": html_trafilatura},
    ".md": {"markdown": markdown},
}
# The demo salon's knowledge base (also the stage 10 benchmark corpus).
KB_DIR = Path(__file__).resolve().parents[3] / "data/rag/corpus"
# The "best" parser per format (chosen by the retrieval benchmark, see README).
DEFAULT = {".pdf": "pymupdf4llm", ".html": "trafilatura", ".md": "markdown"}


def parse(path: Path, parser: str | None = None) -> str:
    options = PARSERS[path.suffix.lower()]
    return options[parser or DEFAULT[path.suffix.lower()]](path)


def load_folder(folder: Path) -> list[tuple[str, str, str]]:
    """(title, markdown, source file name) for every supported file in a folder."""
    return [
        (p.stem, parse(p), p.name) for p in sorted(folder.iterdir()) if p.suffix.lower() in PARSERS
    ]
