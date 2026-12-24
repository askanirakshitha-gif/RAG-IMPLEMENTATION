from typing import Any

from pydantic import BaseModel, Field


class UploadedFileResult(BaseModel):
    success: bool
    filename: str
    document_id: str | None = None
    total_pages: int = 0
    extracted_char_count: int = 0
    empty_pages: int = 0
    chunk_count: int = 0
    extraction_status: str
    message: str | None = None
    error: str | None = None


class UploadResponse(BaseModel):
    success: bool
    total_files: int
    succeeded: int
    failed: int
    files: list[UploadedFileResult]


class HealthResponse(BaseModel):
    status: str
    api_status: str
    llm_provider: str
    llm_model: str | None = None
    llm_configured: bool
    vector_store: str
    embedding_model: str
    index_dir: str
    index_ready: bool
    indexed_documents: int


class QueryRequest(BaseModel):
    question: str = Field(..., description="Question to answer using indexed documents.")
    conversation_id: str | None = Field(
        default=None, description="Optional conversation ID for multi-turn tracking."
    )
    user_id: str | None = Field(
        default=None, description="Optional user ID for context isolation."
    )
    top_k: int | None = Field(
        default=None, gt=0, description="Optional override for retrieved chunk count."
    )


class SourceCitationResponse(BaseModel):
    source: str
    page: int | None = None
    chunk_id: str | None = None
    document_id: str | None = None


class QueryResponse(BaseModel):
    question: str
    answer: str
    sources: list[SourceCitationResponse] = Field(default_factory=list)
    retrieved_chunk_count: int = 0
    conversation_id: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class DocumentInfo(BaseModel):
    document_id: str
    source: str
    total_pages: int | None = None
    chunk_count: int


class DocumentListResponse(BaseModel):
    total_documents: int
    documents: list[DocumentInfo]


class DeleteDocumentResponse(BaseModel):
    success: bool
    document_id: str
    deleted_chunks: int
    message: str
