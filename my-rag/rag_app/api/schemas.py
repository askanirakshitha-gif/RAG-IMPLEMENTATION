from typing import Any

from pydantic import BaseModel, Field


class UploadedFileResult(BaseModel):
    success: bool
    filename: str
    document_id: str | None = None
    version_id: str | None = None
    version_number: int = 1
    total_pages: int = 0
    extracted_char_count: int = 0
    empty_pages: int = 0
    chunk_count: int = 0
    token_warning_count: int = 0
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
    version_number: int | None = None
    section_heading: str | None = None
    bboxes: list[dict[str, Any]] = Field(default_factory=list)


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


class DocumentVersionInfo(BaseModel):
    version_id: str
    document_id: str
    version_number: int
    total_pages: int
    empty_pages: int
    status: str
    created_at: str


class DocumentVersionsResponse(BaseModel):
    document_id: str
    total_versions: int
    versions: list[DocumentVersionInfo]


class ClaimEvidenceResponse(BaseModel):
    id: str
    chunk_id: str | None = None
    document_id: str | None = None
    source: str = "unknown"
    version_number: int | None = None
    page_number: int | None = None
    bboxes: list[dict[str, Any]] = Field(default_factory=list)
    quote: str | None = None
    score: float | None = None
    section_heading: str | None = None


class VerifiedClaimResponse(BaseModel):
    id: str
    claim_text: str
    status: str
    score: float | None = None
    fact_checks: list[str] = Field(default_factory=list)
    evidence: list[ClaimEvidenceResponse] = Field(default_factory=list)


class StreamDonePayload(BaseModel):
    answer_id: str | None = None
    question: str
    answer: str
    sources: list[SourceCitationResponse] = Field(default_factory=list)
    claims: list[VerifiedClaimResponse] = Field(default_factory=list)
    retrieved_chunk_count: int = 0
    conversation_id: str | None = None


class AnswerHistoryItem(BaseModel):
    id: str
    question: str
    answer: str
    conversation_id: str | None = None
    user_id: str | None = None
    model: str | None = None
    freshness_status: str = "valid"
    staleness_reason: str | None = None
    superseded_by_answer_id: str | None = None
    created_at: str


class AnswerListResponse(BaseModel):
    total_answers: int
    answers: list[AnswerHistoryItem]


class RegenerateAnswerResponse(BaseModel):
    old_answer: AnswerHistoryItem
    new_answer: AnswerHistoryItem
    sources: list[SourceCitationResponse] = Field(default_factory=list)
    claims: list[VerifiedClaimResponse] = Field(default_factory=list)


class VersionChangeItem(BaseModel):
    id: str
    document_id: str
    old_version: int
    new_version: int
    change_type: str
    section_heading: str | None = None
    old_page: int | None = None
    new_page: int | None = None
    old_text: str | None = None
    new_text: str | None = None
    similarity_score: float | None = None
    changed_numbers: list[str] = Field(default_factory=list)
    changed_dates: list[str] = Field(default_factory=list)
    changed_obligations: list[str] = Field(default_factory=list)
    created_at: str


class VersionComparisonResponse(BaseModel):
    document_id: str
    total_changes: int
    changes: list[VersionChangeItem]


class ConflictItem(BaseModel):
    id: str
    label: str = "possible_conflict"
    status: str = "pending"
    source_document_id: str
    source_name: str
    source_version: int
    source_page: int | None = None
    source_text: str
    target_document_id: str
    target_name: str
    target_version: int
    target_page: int | None = None
    target_text: str
    nli_contradiction_score: float | None = None
    number_mismatch: bool = False
    reason: str
    created_at: str
    reviewed_at: str | None = None


class ConflictListResponse(BaseModel):
    total_conflicts: int
    conflicts: list[ConflictItem]


class ConflictReviewRequest(BaseModel):
    status: str = Field(..., pattern="^(confirmed|dismissed)$")
