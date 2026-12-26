import io
import os
import uuid
from dataclasses import dataclass, field
from typing import Any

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


def _detect_section_heading(words: list[dict[str, Any]]) -> str | None:
    """Infer a likely section heading from font size/boldness or first short line."""
    if not words:
        return None

    # Group words into approximate horizontal lines using rounded top coordinate.
    lines: dict[float, list[dict[str, Any]]] = {}
    for w in words:
        top_key = round(float(w.get("top", 0.0)), 0)
        lines.setdefault(top_key, []).append(w)

    ordered_lines = [
        sorted(line_words, key=lambda item: float(item.get("x0", 0.0)))
        for _, line_words in sorted(lines.items(), key=lambda pair: pair[0])
    ]
    if not ordered_lines:
        return None

    all_sizes = [float(w.get("size", 0.0) or 0.0) for w in words if w.get("size")]
    median_size = sorted(all_sizes)[len(all_sizes) // 2] if all_sizes else 0.0

    for line_words in ordered_lines[:3]:
        line_text = " ".join(str(w.get("text", "")).strip() for w in line_words).strip()
        if not line_text or len(line_text) > 120:
            continue
        sizes = [float(w.get("size", 0.0) or 0.0) for w in line_words if w.get("size")]
        avg_size = sum(sizes) / len(sizes) if sizes else 0.0
        font_names = " ".join(str(w.get("fontname", "")) for w in line_words).lower()
        is_bold = "bold" in font_names or "black" in font_names
        if (median_size > 0 and avg_size >= median_size * 1.15) or is_bold:
            return line_text

    # Fallback: short standalone title-like first line when multiple lines exist.
    if len(ordered_lines) >= 2:
        first_line = " ".join(
            str(w.get("text", "")).strip() for w in ordered_lines[0]
        ).strip()
        if 3 <= len(first_line) <= 80 and not first_line.endswith("."):
            return first_line

    return None


def _extract_layout_with_pdfplumber(
    content: bytes,
) -> list[dict[str, Any]]:
    """Extract per-page text, word bounding boxes, and section heading via pdfplumber."""
    try:
        import pdfplumber
    except ImportError:
        return []

    pages_layout: list[dict[str, Any]] = []
    try:
        with pdfplumber.open(io.BytesIO(content)) as pdf:
            for page in pdf.pages:
                words = page.extract_words(
                    extra_attrs=["fontname", "size"],
                    keep_blank_chars=False,
                ) or []
                bboxes: list[dict[str, Any]] = [
                    {
                        "x0": round(float(w["x0"]), 2),
                        "top": round(float(w["top"]), 2),
                        "x1": round(float(w["x1"]), 2),
                        "bottom": round(float(w["bottom"]), 2),
                        "text": str(w.get("text", "")),
                    }
                    for w in words
                    if w.get("text")
                ]
                heading = _detect_section_heading(words)
                text = (page.extract_text() or "").strip()
                pages_layout.append(
                    {
                        "text": text,
                        "bboxes": bboxes,
                        "section_heading": heading,
                    }
                )
    except Exception:
        return []

    return pages_layout


def extract_text_from_pdf(
    content: bytes,
    filename: str,
    max_file_size_mb: int = 20,
    *,
    document_id: str | None = None,
    version_number: int = 1,
    version_id: str | None = None,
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

    layout_pages = _extract_layout_with_pdfplumber(content)

    resolved_doc_id = document_id or str(uuid.uuid4())
    documents: list[Document] = []
    empty_pages = 0
    extracted_char_count = 0

    for page_number, page in enumerate(pages, start=1):
        layout = (
            layout_pages[page_number - 1]
            if page_number - 1 < len(layout_pages)
            else {}
        )
        try:
            raw_text = layout.get("text") or page.extract_text() or ""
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
        metadata: dict[str, Any] = {
            "source": safe_name,
            "page": page_number,
            "document_id": resolved_doc_id,
            "total_pages": total_pages,
            "version_number": version_number,
            "is_latest": True,
            "bboxes": layout.get("bboxes", []),
            "section_heading": layout.get("section_heading"),
        }
        if version_id:
            metadata["version_id"] = version_id

        documents.append(
            Document(
                page_content=cleaned_text,
                metadata=metadata,
            )
        )

    if extracted_char_count == 0:
        return IngestionResult(
            document_id=resolved_doc_id,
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
        document_id=resolved_doc_id,
        filename=safe_name,
        total_pages=total_pages,
        extracted_char_count=extracted_char_count,
        empty_pages=empty_pages,
        status=status,
        documents=documents,
        message=message,
    )


IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tiff", ".tif")


def is_image_filename(filename: str) -> bool:
    return _sanitize_filename(filename).lower().endswith(IMAGE_EXTENSIONS)


def extract_text_from_image(
    content: bytes,
    filename: str,
    llm: Any,
    max_file_size_mb: int = 20,
    *,
    document_id: str | None = None,
    version_number: int = 1,
    version_id: str | None = None,
) -> IngestionResult:
    """Validate an uploaded photo with Pillow and extract text/description via Gemini Vision."""
    import base64

    from langchain_core.messages import HumanMessage
    from PIL import Image

    from rag_app.core.generation import _extract_text_content

    safe_name = _sanitize_filename(filename)
    if not safe_name:
        raise PDFIngestionError("Filename is missing.", code="missing_filename")
    if not is_image_filename(safe_name):
        raise PDFIngestionError(
            "Only PDF and image files (PNG, JPG, WEBP, BMP, TIFF) are supported.",
            code="invalid_extension",
        )
    if not content:
        raise PDFIngestionError("Uploaded image file is empty.", code="empty_file")

    max_bytes = max_file_size_mb * 1024 * 1024
    if len(content) > max_bytes:
        raise PDFIngestionError(
            f"Image file exceeds the maximum allowed size of {max_file_size_mb} MB.",
            code="file_too_large",
        )

    try:
        with Image.open(io.BytesIO(content)) as img:
            img_format = (img.format or "PNG").upper()
            mime = f"image/{'jpeg' if img_format == 'JPG' else img_format.lower()}"
            img.verify()
    except Exception as exc:
        raise PDFIngestionError(
            "Invalid or corrupted image file.", code="invalid_image"
        ) from exc

    b64 = base64.b64encode(content).decode("ascii")
    message = HumanMessage(
        content=[
            {
                "type": "text",
                "text": (
                    "Transcribe all readable text in this image accurately. "
                    "If there is little or no text, describe the image concisely and factually."
                ),
            },
            {
                "type": "image_url",
                "image_url": {"url": f"data:{mime};base64,{b64}"},
            },
        ]
    )
    response = llm.invoke([message])
    extracted_text = _extract_text_content(getattr(response, "content", response))
    if not extracted_text:
        raise PDFIngestionError(
            "Could not extract text or description from image.",
            code="empty_image_text",
        )

    resolved_doc_id = document_id or str(uuid.uuid4())
    metadata: dict[str, Any] = {
        "source": safe_name,
        "page": 1,
        "document_id": resolved_doc_id,
        "total_pages": 1,
        "version_number": version_number,
        "is_latest": True,
        "bboxes": [],
        "section_heading": safe_name,
    }
    if version_id:
        metadata["version_id"] = version_id

    return IngestionResult(
        document_id=resolved_doc_id,
        filename=safe_name,
        total_pages=1,
        extracted_char_count=len(extracted_text),
        empty_pages=0,
        status="success",
        documents=[Document(page_content=extracted_text, metadata=metadata)],
        message="Extracted text/description from image.",
    )


def ingest_and_chunk_pdf(
    content: bytes,
    filename: str,
    max_file_size_mb: int = 20,
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
    *,
    document_id: str | None = None,
    version_number: int = 1,
    version_id: str | None = None,
    max_tokens: int | None = None,
) -> tuple[IngestionResult, list[Document]]:
    """Run PDF extraction followed by text chunking with preserved metadata."""
    from rag_app.core.chunking import chunk_documents

    result = extract_text_from_pdf(
        content=content,
        filename=filename,
        max_file_size_mb=max_file_size_mb,
        document_id=document_id,
        version_number=version_number,
        version_id=version_id,
    )
    chunks = (
        chunk_documents(
            result.documents,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            max_tokens=max_tokens,
        )
        if result.documents
        else []
    )
    return result, chunks
