"""Turn a TXT, HTML, DOCX or PDF file into passages that remember their source."""

import re
from dataclasses import dataclass
from pathlib import Path

import docx
from bs4 import BeautifulSoup
from docx.table import Table
from pypdf import PdfReader

# Test fakes carry this line. It is removed so the system cannot use it to detect them.
SYNTHETIC_MARKER = "SYNTHETIC TEST"

BLOCK_TAGS = ["p", "div", "li", "tr", "table", "br", "h1", "h2", "h3", "h4", "h5", "h6"]


class LoadError(ValueError):
    """The file was refused. The message says why."""


@dataclass(frozen=True)
class Passage:
    source: str
    position: int
    text: str


def load_document(path: Path, max_bytes: int = 20_000_000) -> list[Passage]:
    path = Path(path)
    reader = READERS.get(path.suffix.lower())
    if reader is None:
        raise LoadError(f"{path.name}: file type is not supported")
    if path.stat().st_size > max_bytes:
        raise LoadError(f"{path.name}: file is too large (limit {max_bytes} bytes)")
    try:
        blocks = reader(path)
    except LoadError:
        raise
    except Exception as error:  # parser libraries raise many different types
        raise LoadError(f"{path.name}: file could not be read ({type(error).__name__})") from error
    texts = [text for text in map(_clean, blocks) if text]
    if not texts:
        raise LoadError(f"{path.name}: no text found (scanned pages are not supported)")
    return [Passage(path.name, position, text) for position, text in enumerate(texts)]


def _clean(block: str) -> str:
    lines = [line for line in block.splitlines() if SYNTHETIC_MARKER not in line]
    return " ".join(" ".join(lines).split())


def _paragraphs(text: str) -> list[str]:
    return re.split(r"\n\s*\n", text)


def _read_txt(path: Path) -> list[str]:
    raw = path.read_bytes()
    if b"\x00" in raw:
        raise LoadError(f"{path.name}: this is not a text file")
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = raw.decode("cp1252", errors="replace")
    return _paragraphs(text)


def _read_html(path: Path) -> list[str]:
    soup = BeautifulSoup(path.read_bytes(), "html.parser")
    # ix:header holds the hidden XBRL facts, which are our answer key.
    for tag in soup(["script", "style", "ix:header"]):
        tag.decompose()
    for tag in soup.find_all(style=re.compile(r"display\s*:\s*none", re.I)):
        tag.decompose()
    # Line breaks inside the HTML source are only spacing.
    for string in soup.find_all(string=True):
        string.replace_with(re.sub(r"\s+", " ", string))
    for cell in soup.find_all(["td", "th"]):
        if cell.find_next_sibling(["td", "th"]):
            cell.append(" | ")
    for tag in soup.find_all(BLOCK_TAGS):
        tag.insert_before("\n\n")
        tag.insert_after("\n\n")
    return _paragraphs(soup.get_text())


def _read_docx(path: Path) -> list[str]:
    blocks = []
    for item in docx.Document(str(path)).iter_inner_content():
        if isinstance(item, Table):
            blocks.extend(" | ".join(cell.text for cell in row.cells) for row in item.rows)
        else:
            blocks.append(item.text)
    return blocks


def _read_pdf(path: Path) -> list[str]:
    blocks = []
    for page in PdfReader(path).pages:
        blocks.extend(_paragraphs(page.extract_text() or ""))
    return blocks


READERS = {
    ".txt": _read_txt,
    ".html": _read_html,
    ".htm": _read_html,
    ".docx": _read_docx,
    ".pdf": _read_pdf,
}
