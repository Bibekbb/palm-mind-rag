import pymupdf
import pytest
from app.services.extractor import (
    DocumentExtractionError, extract_pdf_text, extract_txt_text, extract_text
)

def make_pdf(text="Hello PDF"):
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 72), text)
    data = doc.tobytes()
    doc.close()
    return data

def test_extract_txt_utf8():
    assert extract_txt_text("Hello Nepal".encode()) == "Hello Nepal"

def test_extract_txt_utf8_bom():
    assert extract_txt_text(b"\xef\xbb\xbfHello") == "Hello"

def test_extract_txt_latin1_fallback():
    assert extract_txt_text("café".encode("latin-1")) == "café"

@pytest.mark.parametrize("content", [b"", b"   "])
def test_extract_txt_rejects_empty(content):
    with pytest.raises(DocumentExtractionError):
        extract_txt_text(content)

def test_extract_pdf_text():
    assert "Hello PDF" in extract_pdf_text(make_pdf())

def test_extract_pdf_rejects_empty():
    with pytest.raises(DocumentExtractionError):
        extract_pdf_text(b"")

def test_extract_pdf_rejects_invalid_pdf():
    with pytest.raises(DocumentExtractionError):
        extract_pdf_text(b"not a pdf")

def test_extract_pdf_without_text():
    doc = pymupdf.open()
    doc.new_page()
    content = doc.tobytes()
    doc.close()
    with pytest.raises(DocumentExtractionError, match="No extractable text"):
        extract_pdf_text(content)

def test_extract_text_dispatches_txt():
    assert extract_text(b"Hello", "sample.TXT") == "Hello"

def test_extract_text_dispatches_pdf():
    assert "Hello PDF" in extract_text(make_pdf(), "sample.pdf")

def test_extract_text_rejects_unsupported_extension():
    with pytest.raises(DocumentExtractionError, match="Unsupported"):
        extract_text(b"hello", "sample.docx")
