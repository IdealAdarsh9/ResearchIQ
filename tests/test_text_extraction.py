import pytest
from docx import Document
from pypdf import PdfWriter

from researchiq.services.exceptions import ExtractionError
from researchiq.services.text_extraction import extract_pages


def test_txt_strips_bom_and_nul(tmp_path):
    path = tmp_path / "a.txt"
    path.write_bytes(b"\xef\xbb\xbfhello\x00 world")
    assert extract_pages(path) == [{"page": None, "text": "hello world"}]


def test_docx_keeps_paragraph_and_table_order(tmp_path):
    doc = Document()
    doc.add_paragraph("before")
    table = doc.add_table(rows=1, cols=2)
    table.cell(0, 0).text, table.cell(0, 1).text = "a", "b"
    doc.add_paragraph("after")
    path = tmp_path / "a.docx"
    doc.save(path)
    assert extract_pages(path)[0]["text"] == "before\na | b\nafter"


def test_blank_pdf_reports_no_text(tmp_path):
    writer = PdfWriter()
    writer.add_blank_page(width=200, height=200)
    path = tmp_path / "a.pdf"
    writer.write(path)
    with pytest.raises(ExtractionError, match="OCR"):
        extract_pages(path)


def test_corrupt_pdf_is_a_safe_error(tmp_path):
    path = tmp_path / "a.pdf"
    path.write_bytes(b"%PDF-1.7 garbage")
    with pytest.raises(ExtractionError):
        extract_pages(path)
