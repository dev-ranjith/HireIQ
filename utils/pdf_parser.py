
import pymupdf


def extract_pdf_text(pdf_bytes: bytes) -> str:
    """Extract text from a PDF resume."""

    if not pdf_bytes:
        raise ValueError("The uploaded PDF is empty.")

    with pymupdf.open(
        stream=pdf_bytes,
        filetype="pdf"
    ) as document:

        if document.needs_pass:
            raise ValueError("Password-protected PDFs are not supported.")

        text = "\n".join(
            page.get_text() for page in document
        )

    if not text.strip():
        raise ValueError("No readable text found in the PDF.")

    return text.strip()
