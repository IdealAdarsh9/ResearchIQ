"""Pure, synchronous text extraction. No database or HTTP concerns."""

import zipfile
from pathlib import Path
from typing import TypedDict

from docx import Document as DocxDocument
from docx.table import Table
from pypdf import PdfReader

from researchiq.core.config import settings
from researchiq.services.exceptions import ExtractionError

MAX_DOCX_UNCOMPRESSED_BYTES = 100 * 1024 * 1024


class Page(TypedDict):
    page: int | None  # 1-based for PDFs; None when the format has no pages
    text: str


def _clean(text: str) -> str:
    # PostgreSQL cannot store NUL characters; lone surrogates are not valid UTF-8.
    text = text.replace("\x00", "")
    return text.encode("utf-8", "ignore").decode("utf-8").strip()


def _extract_pdf(path: Path) -> list[Page]:
    reader = PdfReader(path)
    if reader.is_encrypted:
        raise ExtractionError("Password-protected PDFs are not supported.")
    if len(reader.pages) > settings.max_pdf_pages:
        raise ExtractionError(f"PDF has more than {settings.max_pdf_pages} pages.")

    pages: list[Page] = []
    total = 0
    for number, pdf_page in enumerate(reader.pages, start=1):
        text = _clean(pdf_page.extract_text() or "")
        total += len(text)
        if total > settings.max_extracted_chars:
            raise ExtractionError("Document contains too much text.")
        pages.append({"page": number, "text": text})
    return pages


def _extract_docx(path: Path) -> list[Page]:
    with zipfile.ZipFile(path) as archive:
        if sum(i.file_size for i in archive.infolist()) > MAX_DOCX_UNCOMPRESSED_BYTES:
            raise ExtractionError("DOCX is too large when decompressed.")

    blocks: list[str] = []
    # iter_inner_content keeps paragraphs and tables in reading order.
    for block in DocxDocument(str(path)).iter_inner_content():
        if isinstance(block, Table):
            blocks.extend(" | ".join(c.text for c in row.cells) for row in block.rows)
        else:
            blocks.append(block.text)
    return [{"page": None, "text": _clean("\n".join(blocks))}]


def _extract_txt(path: Path) -> list[Page]:
    try:
        raw = path.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError as error:
        raise ExtractionError("Text files must be UTF-8 encoded.") from error
    return [{"page": None, "text": _clean(raw)}]


EXTRACTORS = {".pdf": _extract_pdf, ".docx": _extract_docx, ".txt": _extract_txt}


def extract_pages(path: Path) -> list[Page]:
    extractor = EXTRACTORS.get(path.suffix.lower())
    if extractor is None:
        raise ExtractionError("Unsupported file type.")
    if not path.is_file():
        raise ExtractionError("The stored file is missing.")

    try:
        pages = extractor(path)
    except ExtractionError:
        raise
    except Exception as error:
        raise ExtractionError("The file is corrupt or could not be parsed.") from error

    total = sum(len(p["text"]) for p in pages)
    if total == 0:
        raise ExtractionError("No extractable text. Scanned documents need OCR.")
    if total > settings.max_extracted_chars:
        raise ExtractionError("Document contains too much text.")
    return pages
