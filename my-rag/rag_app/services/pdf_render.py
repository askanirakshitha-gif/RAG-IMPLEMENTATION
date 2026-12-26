import io
import os
import re
import shutil
from pathlib import Path

_BASE_DIR = Path(__file__).resolve().parent.parent.parent
_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9_-]+$")


def _resolve_upload_dir(upload_dir: str) -> Path:
    path = Path(upload_dir)
    if path.is_absolute():
        return path
    return (_BASE_DIR / path).resolve()


def _validate_doc_id(document_id: str) -> str:
    cleaned = document_id.strip()
    if not cleaned or not _SAFE_ID_RE.match(cleaned):
        raise ValueError("Invalid document ID.")
    return cleaned


def save_pdf_version(
    content: bytes,
    *,
    upload_dir: str,
    document_id: str,
    version_number: int,
) -> Path:
    safe_id = _validate_doc_id(document_id)
    if version_number < 1:
        raise ValueError("version_number must be >= 1.")

    target_dir = _resolve_upload_dir(upload_dir) / safe_id
    os.makedirs(target_dir, exist_ok=True)
    target_path = target_dir / f"v{version_number}.pdf"
    target_path.write_bytes(content)
    return target_path


def get_pdf_version_path(
    *,
    upload_dir: str,
    document_id: str,
    version_number: int,
) -> Path:
    safe_id = _validate_doc_id(document_id)
    base_dir = _resolve_upload_dir(upload_dir)
    target_path = (base_dir / safe_id / f"v{version_number}.pdf").resolve()
    if base_dir not in target_path.parents:
        raise ValueError("Invalid PDF path.")
    return target_path


def render_pdf_page_png(
    pdf_path: Path,
    page_number: int,
    *,
    scale: float = 1.5,
) -> tuple[bytes, float, float]:
    """Render a 1-indexed PDF page to PNG bytes using pypdfium2.

    Returns ``(png_bytes, pdf_width_points, pdf_height_points)`` so callers
    can overlay ``pdfplumber`` bounding boxes accurately.
    """
    import pypdfium2 as pdfium

    if not pdf_path.exists():
        raise FileNotFoundError(f"Stored PDF not found: {pdf_path}")

    doc = pdfium.PdfDocument(str(pdf_path))
    try:
        total_pages = len(doc)
        if page_number < 1 or page_number > total_pages:
            raise IndexError(
                f"Page {page_number} out of range (1..{total_pages})."
            )
        page = doc[page_number - 1]
        pdf_width, pdf_height = page.get_size()
        bitmap = page.render(scale=scale)
        pil_image = bitmap.to_pil()
        buf = io.BytesIO()
        pil_image.save(buf, format="PNG")
        return buf.getvalue(), float(pdf_width), float(pdf_height)
    finally:
        doc.close()


def delete_document_pdfs(
    *,
    upload_dir: str,
    document_id: str,
) -> int:
    """Delete all stored PDF version files for ``document_id`` safely.

    Returns the number of PDF files removed.
    """
    safe_id = _validate_doc_id(document_id)
    base_dir = _resolve_upload_dir(upload_dir)
    target_dir = (base_dir / safe_id).resolve()
    if base_dir not in target_dir.parents or not target_dir.exists():
        return 0

    pdf_count = sum(1 for p in target_dir.glob("*.pdf") if p.is_file())
    shutil.rmtree(target_dir, ignore_errors=False)
    return pdf_count
