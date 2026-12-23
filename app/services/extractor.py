
from pathlib import Path

import pymupdf


class DocumentExtractionError(Exception):
    """Raised when document text extraction fails."""


def extract_pdf_text(content: bytes) -> str:
    if not content:
        raise DocumentExtractionError("PDF file is empty.")

    try:
        with pymupdf.open(stream=content, filetype="pdf") as pdf:
            if pdf.is_encrypted:
                raise DocumentExtractionError(
                    "Encrypted PDF files are not supported."
                )

            pages = [
                page.get_text("text")
                for page in pdf
            ]

        text = "\n\n".join(pages).strip()

        if not text:
            raise DocumentExtractionError(
                "No extractable text found in PDF."
            )

        return text

    except DocumentExtractionError:
        raise

    except Exception as exc:
        raise DocumentExtractionError(
            f"Failed to extract PDF text: {exc}"
        ) from exc


def extract_txt_text(content: bytes) -> str:
    if not content:
        raise DocumentExtractionError("TXT file is empty.")

    try:
        text = content.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = content.decode("latin-1")

    text = text.strip()

    if not text:
        raise DocumentExtractionError(
            "No readable text found in TXT file."
        )

    return text


def extract_text(content: bytes, filename: str) -> str:
    extension = Path(filename).suffix.lower()

    if extension == ".pdf":
        return extract_pdf_text(content)

    if extension == ".txt":
        return extract_txt_text(content)

    raise DocumentExtractionError(
        "Unsupported file format. Only PDF and TXT are allowed."
    )
