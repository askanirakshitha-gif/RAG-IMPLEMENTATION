import logging
import uuid
from typing import Any, Iterable

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from rag_app.config import get_settings

logger = logging.getLogger(__name__)


def validate_chunk_settings(chunk_size: int, chunk_overlap: int) -> None:
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero.")
    if not 0 <= chunk_overlap < chunk_size:
        raise ValueError(
            "chunk_overlap must be >= 0 and strictly less than chunk_size."
        )


def _get_default_max_tokens(model_name: str | None = None) -> int:
    settings = get_settings()
    if settings.embedding_max_tokens is not None and settings.embedding_max_tokens > 0:
        return settings.embedding_max_tokens

    # Common sentence-transformers limit for all-MiniLM-L6-v2.
    if (model_name or settings.embedding_model).endswith("all-MiniLM-L6-v2"):
        return 256
    return 512


def estimate_token_count(text: str) -> int:
    """Fast, offline-safe token count estimate (approx. words/punctuation)."""
    cleaned = text.strip()
    if not cleaned:
        return 0
    # Conservative estimate using whitespace tokens & char-based fallback.
    word_count = len(cleaned.split())
    char_estimate = max(1, len(cleaned) // 4)
    return max(word_count, char_estimate)


def _filter_bboxes_for_chunk(
    page_bboxes: list[dict[str, Any]],
    chunk_text: str,
) -> list[dict[str, Any]]:
    """Return word bounding boxes from the page that appear in this chunk."""
    if not page_bboxes:
        return []

    chunk_tokens = set(chunk_text.split())
    if not chunk_tokens:
        return []

    matched = [
        b for b in page_bboxes if str(b.get("text", "")).strip() in chunk_tokens
    ]
    return matched


def build_text_splitter(
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
) -> tuple[RecursiveCharacterTextSplitter, int, int]:
    settings = get_settings()
    resolved_size = settings.chunk_size if chunk_size is None else chunk_size
    resolved_overlap = (
        settings.chunk_overlap if chunk_overlap is None else chunk_overlap
    )
    validate_chunk_settings(resolved_size, resolved_overlap)

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=resolved_size,
        chunk_overlap=resolved_overlap,
        length_function=len,
        is_separator_regex=False,
    )
    return splitter, resolved_size, resolved_overlap


def chunk_documents(
    documents: Iterable[Document],
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
    *,
    max_tokens: int | None = None,
) -> list[Document]:
    """Split page-level Documents into overlapping chunks with accurate metadata.

    Each input Document is split independently so every resulting chunk always
    maps back to its exact source page number (no cross-page misattribution).
    Preserves bounding boxes, section heading, and version metadata, and logs a
    warning if a chunk exceeds the embedding model's token limit.
    """
    splitter, _, _ = build_text_splitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    token_limit = max_tokens if max_tokens is not None else _get_default_max_tokens()

    raw_chunks: list[Document] = []
    for doc in documents:
        if doc is None or not doc.page_content or not doc.page_content.strip():
            continue

        base_meta = dict(doc.metadata or {})
        doc_id = base_meta.get("document_id") or str(uuid.uuid4())
        source = base_meta.get("source", "unknown")
        page = base_meta.get("page")
        page_bboxes = base_meta.get("bboxes") or []
        section_heading = base_meta.get("section_heading")
        version_number = int(base_meta.get("version_number", 1))
        is_latest = bool(base_meta.get("is_latest", True))

        page_chunks = splitter.split_text(doc.page_content.strip())
        for text in page_chunks:
            cleaned = text.strip()
            if not cleaned:
                continue

            token_count = estimate_token_count(cleaned)
            exceeds_limit = token_count > token_limit
            if exceeds_limit:
                logger.warning(
                    "Chunk from '%s' (page=%s, version=%s) has ~%d tokens, "
                    "exceeding embedding model token limit (%d).",
                    source,
                    page,
                    version_number,
                    token_count,
                    token_limit,
                )

            metadata = dict(base_meta)
            metadata["document_id"] = doc_id
            metadata["source"] = source
            metadata["version_number"] = version_number
            metadata["is_latest"] = is_latest
            metadata["bboxes"] = _filter_bboxes_for_chunk(page_bboxes, cleaned)
            metadata["section_heading"] = section_heading
            metadata["token_count"] = token_count
            metadata["exceeds_token_limit"] = exceeds_limit
            if page is not None:
                metadata["page"] = page

            raw_chunks.append(Document(page_content=cleaned, metadata=metadata))

    total_chunks = len(raw_chunks)
    for chunk_index, chunk in enumerate(raw_chunks):
        doc_id = chunk.metadata["document_id"]
        version_number = chunk.metadata["version_number"]
        chunk.metadata["chunk_index"] = chunk_index
        chunk.metadata["total_chunks"] = total_chunks
        if version_number > 1:
            chunk.metadata["chunk_id"] = f"{doc_id}_v{version_number}_chunk_{chunk_index}"
        else:
            chunk.metadata["chunk_id"] = f"{doc_id}_chunk_{chunk_index}"

    return raw_chunks
