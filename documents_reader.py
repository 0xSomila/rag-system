"""Reads the files in documents/ and splits them into passages small enough to search."""

import json
import logging
import re
from datetime import date
from pathlib import Path

from docx import Document
from docx.table import Table
from pypdf import PdfReader

PASSAGE_CHARS = 1200
OVERLAP_LINES = 2
FILE_TYPES = {".pdf", ".docx", ".md", ".txt"}

logging.getLogger("pypdf").setLevel(logging.ERROR)


def clean(text):
    """Drop blank lines and page footers; shrink wide gaps but keep table columns apart."""
    lines = (re.sub(r"\s{3,}", "   ", line.strip()) for line in text.splitlines())
    return [line for line in lines if line and not re.search(r"\bPage \d+( of \d+)?$", line)]


def read_pdf(path):
    for number, page in enumerate(PdfReader(path).pages, start=1):
        plain = page.extract_text()
        layout = page.extract_text(extraction_mode="layout")  # keeps table rows together
        # Layout mode occasionally loses text; use the plain version if it did.
        complete = len("".join(layout.split())) >= 0.9 * len("".join(plain.split()))
        yield f"page {number}", clean(layout if complete else plain)


def is_heading(paragraph):
    return bool(paragraph.style and (paragraph.style.name or "").startswith("Heading"))


def read_docx(path):
    section, lines = "start", []
    for block in Document(path).iter_inner_content():
        if isinstance(block, Table):
            for row in block.rows:
                cells = dict.fromkeys(" ".join(cell.text.split()) for cell in row.cells)
                lines.append("   ".join(cell for cell in cells if cell))
        elif block.text.strip() and is_heading(block):
            yield section, clean("\n".join(lines))
            section, lines = block.text.strip(), []
        else:
            lines.append(block.text)
    yield section, clean("\n".join(lines))


def read_text(path):
    section, lines = "start", []
    for line in path.read_text(encoding="utf-8").splitlines():
        if heading := re.match(r"#{1,4}\s+(.+)", line):
            yield section, clean("\n".join(lines))
            section, lines = heading[1].strip(), []
        else:
            lines.append(line)
    yield section, clean("\n".join(lines))


READERS = {".pdf": read_pdf, ".docx": read_docx, ".md": read_text, ".txt": read_text}


def split(lines):
    """Group lines into passages, repeating the last lines so ideas aren't cut in half."""
    passage, size, new = [], 0, 0
    for line in lines:
        if new and size + len(line) > PASSAGE_CHARS:
            yield "\n".join(passage)
            passage = passage[-OVERLAP_LINES:]
            size, new = sum(map(len, passage)), 0
        passage.append(line)
        size += len(line)
        new += 1
    if new:
        yield "\n".join(passage)


def redact(text, redactions):
    """Swap private names for a neutral word, longest first so full names go in one piece."""
    for name in sorted(redactions, key=len, reverse=True):
        pattern = r"\b" + r"\s+".join(map(re.escape, name.split())) + r"\b"
        text = re.sub(pattern, lambda _: redactions[name], text, flags=re.IGNORECASE)
    return text


def list_files(folder):
    return sorted(p for p in Path(folder).iterdir() if p.suffix.lower() in FILE_TYPES)


def load_passages(folder, sources_path, redactions=None):
    """Return one record per passage, with the document title, date and place it came from."""
    sources = json.loads(Path(sources_path).read_text(encoding="utf-8"))
    passages = []
    for path in list_files(folder):
        modified = date.fromtimestamp(path.stat().st_mtime).isoformat()
        info = {"title": path.stem, "date": modified, **sources.get(path.name, {})}
        for place, lines in READERS[path.suffix.lower()](path):
            place = redact(place, redactions or {})
            parts = list(split(redact("\n".join(lines), redactions or {}).splitlines()))
            for number, text in enumerate(parts, start=1):
                passages.append({
                    "id": len(passages),
                    "file": path.name,
                    "title": info["title"],
                    "date": info["date"],
                    "approved": info.get("approved", False),
                    "place": f"{place}, part {number}" if len(parts) > 1 else place,
                    "text": text,
                })
    return passages
