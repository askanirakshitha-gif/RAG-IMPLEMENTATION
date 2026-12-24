import io
import os
import uuid
from dataclasses import dataclass, field

from langchain_core.documents import Document
from pypdf import PdfReader
from pypdf.errors import EmptyFileError, PdfReadError

PDF_MAGIC_BYTES = b"%PDF-"


class PDFIngestionError(ValueError):
    """Raised when an uploaded PDF cannot be validated or parsed."""

    def __init__(self, message: str, code: str = "pdf_error") -> None:
        super().__init__(message)
        self.message = message
        self.code = code


@dataclass
class IngestionResult:
    document_id: str
    filename: str
    total_pages: int
    extracted_char_count: int
    empty_pages: int
    status: str
    documents: list[Document] = field(default_factory=list)
    message: str | None = None


def _sanitize_filename(filename: str) -> str:
    return os.path.basename(filename or "").strip()


def validate_pdf_bytes(
    content: bytes,
    filename: str,
    max_file_size_mb: int = 20,
) -> str:
    safe_name = _sanitize_filename(filename)

    if not safe_name:
        raise PDFIngestionError("Filename is missing.", code="missing_filename")

    if not safe_name.lower().endswith(".pdf"):
        raise PDFIngestionError(
            "Only PDF files are supported.", code="invalid_extension"
        )

    if not content:
        raise PDFIngestionError(
            "Uploaded PDF file is empty.", code="empty_file"
        )

    max_bytes = max_file_size_mb * 1024 * 1024
    if len(content) > max_bytes:
        raise PDFIngestionError(
            f"PDF file exceeds the maximum allowed size of {max_file_size_mb} MB.",
            code="file_too_large",
        )

    # Do not trust the extension alone; verify the PDF header signature.
    if PDF_MAGIC_BYTES not in content[:1024]:
        raise PDFIngestionError(
            "Invalid PDF content. File does not have a valid PDF header.",
            code="invalid_pdf",
        )

    return safe_name


def extract_text_from_pdf(
    content: bytes,
    filename: str,
    max_file_size_mb: int = 20,
) -> IngestionResult:
    safe_name = validate_pdf_bytes(
        content=content,
        filename=filename,
        max_file_size_mb=max_file_size_mb,
    )

    try:
        reader = PdfReader(io.BytesIO(content))
        if reader.is_encrypted:
            raise PDFIngestionError(
                "Encrypted PDF files are not supported.",
                code="encrypted_pdf",
            )
        pages = list(reader.pages)
    except PDFIngestionError:
        raise
    except EmptyFileError as exc:
        raise PDFIngestionError(
            "Uploaded PDF file is empty.", code="empty_file"
        ) from exc
    except PdfReadError as exc:
        raise PDFIngestionError(
            "Corrupted or unreadable PDF file.", code="corrupted_pdf"
        ) from exc
    except Exception as exc:
        raise PDFIngestionError(
            "Unable to parse PDF file. It may be corrupted or unsupported.",
            code="corrupted_pdf",
        ) from exc

    total_pages = len(pages)
    if total_pages == 0:
        raise PDFIngestionError(
            "PDF file contains no pages.", code="empty_pdf"
        )

    document_id = str(uuid.uuid4())
    documents: list[Document] = []
    empty_pages = 0
    extracted_char_count = 0

    for page_number, page in enumerate(pages, start=1):
        try:
            raw_text = page.extract_text() or ""
        except Exception as exc:
            raise PDFIngestionError(
                f"Failed to extract text from page {page_number}.",
                code="corrupted_pdf",
            ) from exc

        cleaned_text = raw_text.strip()
        if not cleaned_text:
            empty_pages += 1
            continue

        extracted_char_count += len(cleaned_text)
        documents.append(
            Document(
                page_content=cleaned_text,
                metadata={
                    "source": safe_name,
                    "page": page_number,
                    "document_id": document_id,
                    "total_pages": total_pages,
                },
            )
        )

    if extracted_char_count == 0:
        return IngestionResult(
            document_id=document_id,
            filename=safe_name,
            total_pages=total_pages,
            extracted_char_count=0,
            empty_pages=empty_pages,
            status="ocr_required",
            documents=[],
            message=(
                "No extractable text found in this PDF. "
                "If it is a scanned PDF, OCR is not implemented yet."
            ),
        )

    if empty_pages > 0:
        status = "partial"
        message = (
            f"Extracted text from {total_pages - empty_pages} of {total_pages} pages "
            f"({empty_pages} empty page(s) skipped)."
        )
    else:
        status = "success"
        message = f"Extracted text from all {total_pages} page(s)."

    return IngestionResult(
        document_id=document_id,
        filename=safe_name,
        total_pages=total_pages,
        extracted_char_count=extracted_char_count,
        empty_pages=empty_pages,
        status=status,
        documents=documents,
        message=message,
    )


def ingest_and_chunk_pdf(
    content: bytes,
    filename: str,
    max_file_size_mb: int = 20,
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
) -> tuple[IngestionResult, list[Document]]:
    """Run PDF extraction followed by text chunking with preserved metadata."""
    from rag_app.core.chunking import chunk_documents

    result = extract_text_from_pdf(
        content=content,
        filename=filename,
        max_file_size_mb=max_file_size_mb,
    )
    chunks = (
        chunk_documents(
            result.documents,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
        if result.documents
        else []
    )
    return result, chunks
