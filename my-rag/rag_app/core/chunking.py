import uuid
from typing import Iterable

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from rag_app.config import get_settings


def validate_chunk_settings(chunk_size: int, chunk_overlap: int) -> None:
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero.")
    if not 0 <= chunk_overlap < chunk_size:
        raise ValueError(
            "chunk_overlap must be >= 0 and strictly less than chunk_size."
        )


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
) -> list[Document]:
    """Split page-level Documents into overlapping chunks with accurate metadata.

    Each input Document is split independently so every resulting chunk always
    maps back to its exact source page number (no cross-page misattribution).
    """
    splitter, _, _ = build_text_splitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )

    raw_chunks: list[Document] = []
    for doc in documents:
        if doc is None or not doc.page_content or not doc.page_content.strip():
            continue

        base_meta = dict(doc.metadata or {})
        doc_id = base_meta.get("document_id") or str(uuid.uuid4())
        source = base_meta.get("source", "unknown")
        page = base_meta.get("page")

        page_chunks = splitter.split_text(doc.page_content.strip())
        for text in page_chunks:
            cleaned = text.strip()
            if not cleaned:
                continue

            metadata = dict(base_meta)
            metadata["document_id"] = doc_id
            metadata["source"] = source
            if page is not None:
                metadata["page"] = page

            raw_chunks.append(Document(page_content=cleaned, metadata=metadata))

    total_chunks = len(raw_chunks)
    for chunk_index, chunk in enumerate(raw_chunks):
        doc_id = chunk.metadata["document_id"]
        chunk.metadata["chunk_index"] = chunk_index
        chunk.metadata["total_chunks"] = total_chunks
        chunk.metadata["chunk_id"] = f"{doc_id}_chunk_{chunk_index}"

    return raw_chunks
