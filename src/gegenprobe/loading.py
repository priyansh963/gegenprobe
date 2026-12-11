"""Turn a TXT, HTML, DOCX or PDF file into passages that remember their source."""

import re
from dataclasses import dataclass
from pathlib import Path

import docx
from bs4 import BeautifulSoup
from bs4.element import PreformattedString
from docx.table import Table
from pypdf import PdfReader

# Test fakes carry this line. It is removed so the system cannot use it to detect them.
SYNTHETIC_MARKER = "SYNTHETIC TEST"

# Readers put this in front of a line that the file itself marks as a heading,
# followed by one digit for the level. Real text never contains a null byte.
HEADING_MARK = "\x00"
# A line like "Family history:" is guessed to be a heading. It ranks below marked ones.
GUESSED_LEVEL = 7
GUESSED_MAX_LENGTH = 60

BLOCK_TAGS = ["p", "div", "li", "tr", "table", "br", "h1", "h2", "h3", "h4", "h5", "h6"]


class LoadError(ValueError):
    """The file was refused. The message says why."""


@dataclass(frozen=True)
class Passage:
    source: str
    position: int
    text: str
    heading: str = ""  # the heading(s) above the text, kept apart so quotes stay exact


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
    found = _under_headings(blocks)
    if not found:
        raise LoadError(f"{path.name}: no text found (scanned pages are not supported)")
    return [
        Passage(path.name, position, text, heading)
        for position, (heading, text) in enumerate(found)
    ]


def _under_headings(blocks: list[str]) -> list[tuple[str, str]]:
    """Pair each piece of text with the headings above it.

    A heading lasts until the next heading of the same or a higher level. A heading
    with nothing under it is kept as ordinary text, so no words are lost.
    """
    found: list[tuple[str, str]] = []
    open_headings: list[list] = []  # [level, title, line as written, has content]
    buffer: list[str] = []

    def path_of() -> str:
        return " > ".join(title for _, title, _, _ in open_headings)

    def flush() -> None:
        text = _clean("\n".join(buffer))
        buffer.clear()
        if text:
            found.append((path_of(), text))
            for heading in open_headings:
                heading[3] = True

    def close(level: int) -> None:
        while open_headings and open_headings[-1][0] >= level:
            _, _, written, has_content = open_headings.pop()
            if not has_content:
                found.append((path_of(), written))
                for heading in open_headings:
                    heading[3] = True

    for block in blocks:
        for line in block.splitlines():
            heading = _as_heading(line)
            if heading:
                flush()
                level, title, written = heading
                close(level)
                open_headings.append([level, title, written, False])
            else:
                buffer.append(line)
        flush()
    close(0)
    return found


def _as_heading(line: str) -> tuple[int, str, str] | None:
    line = line.strip()
    if SYNTHETIC_MARKER in line:
        return None
    if line.startswith(HEADING_MARK):
        level, written = int(line[1]), " ".join(line[2:].split())
    elif line.endswith(":") and len(line) <= GUESSED_MAX_LENGTH:
        level, written = GUESSED_LEVEL, " ".join(line.split())
    else:
        return None
    title = written.rstrip(":").strip()
    return (level, title, written) if title else None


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
        if isinstance(string, PreformattedString):  # comments, doctype and the like are not shown
            string.extract()
        else:
            string.replace_with(re.sub(r"\s+", " ", string))
    for tag in soup.find_all(["h1", "h2", "h3", "h4", "h5", "h6"]):
        title = tag.get_text().replace(HEADING_MARK, "").strip()
        tag.clear()
        if title:
            tag.append(f"{HEADING_MARK}{tag.name[1]}{title}")
    for table in soup.find_all("table"):
        if not table.find("table"):  # layout tables that hold other tables stay as they are
            _replace_table(table)
    for cell in soup.find_all(["td", "th"]):
        if cell.find_next_sibling(["td", "th"]):
            cell.append(" | ")
    for tag in soup.find_all(BLOCK_TAGS):
        tag.insert_before("\n\n")
        tag.insert_after("\n\n")
    return _paragraphs(soup.get_text())


def _table_rows(rows: list[list[str]], marked: bool, merged: bool) -> list[str]:
    """Write each row as text, naming each value after its column where that is safe.

    The first row counts as the column headings if the file marks it so, or if the
    table has at least three columns. Tables with merged cells are not labelled.
    """
    plain = [" | ".join(row) for row in rows]
    if len(rows) < 2 or merged or not (marked or len(rows[0]) >= 3):
        return plain
    headings = [cell.rstrip(":").strip() for cell in rows[0]]
    written, odd_width = [], False
    for row, unchanged in zip(rows[1:], plain[1:]):
        if len(row) != len(headings):
            written.append(unchanged)
            odd_width = True
            continue
        written.append(
            " | ".join(f"{name}: {value}" if name else value
                       for name, value in zip(headings, row) if value)
        )
    # Keep the heading row if some row could not be matched to it.
    return [plain[0], *written] if odd_width else written


def _replace_table(table) -> None:
    rows, marked, merged = [], False, False
    for tr in table.find_all("tr"):
        cells = tr.find_all(["td", "th"], recursive=False)
        if not cells:
            continue
        if not rows:
            marked = tr.parent.name == "thead" or all(c.name == "th" for c in cells)
        merged = merged or any(c.get(a, "1") != "1" for c in cells for a in ("colspan", "rowspan"))
        for cell in cells:
            for inner in cell.find_all(BLOCK_TAGS):  # keep one row on one line
                inner.insert_before(" ")
                inner.unwrap()
        rows.append([" ".join(c.get_text().replace(HEADING_MARK, "").split()) for c in cells])
    caption = table.find("caption")
    lines = [caption.get_text()] if caption else []
    lines += _table_rows(rows, marked, merged)
    table.replace_with("\n\n" + "\n\n".join(lines) + "\n\n")


def _docx_table_rows(table: Table) -> list[str]:
    rows = [[" ".join(cell.text.split()) for cell in row.cells] for row in table.rows]
    if not rows:
        return []
    marked = bool(table.rows[0]._tr.xpath("./w:trPr/w:tblHeader"))
    # A cell merged sideways appears twice in the same row.
    merged = any(len({cell._tc for cell in row.cells}) < len(row.cells) for row in table.rows)
    return _table_rows(rows, marked, merged)


def _read_docx(path: Path) -> list[str]:
    blocks = []
    for item in docx.Document(str(path)).iter_inner_content():
        if isinstance(item, Table):
            blocks.extend(_docx_table_rows(item))
        else:
            blocks.append(_mark_docx_heading(item))
    return blocks


def _mark_docx_heading(paragraph) -> str:
    style = paragraph.style.name if paragraph.style is not None else ""
    match = re.fullmatch(r"Heading ([1-6])|Title", style or "")
    text = " ".join(paragraph.text.split())
    if not match or not text:
        return paragraph.text
    return f"{HEADING_MARK}{match.group(1) or 0}{text}"


def _read_pdf(path: Path) -> list[str]:
    blocks = []
    for page in PdfReader(path).pages:
        blocks.extend(_paragraphs((page.extract_text() or "").replace(HEADING_MARK, "")))
    return blocks


READERS = {
    ".txt": _read_txt,
    ".html": _read_html,
    ".htm": _read_html,
    ".docx": _read_docx,
    ".pdf": _read_pdf,
}
