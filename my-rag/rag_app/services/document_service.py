import hashlib
import json
import uuid
from datetime import datetime, timezone
from typing import Any

from langchain_core.documents import Document
from sqlalchemy import delete, or_, select
from sqlalchemy.orm import Session

from rag_app.db.models import (
    AnswerRecord,
    ChunkRecord,
    ClaimEvidenceRecord,
    ClaimRecord,
    DocumentConflictRecord,
    DocumentRecord,
    DocumentVersionRecord,
    VersionComparisonRecord,
)


def compute_file_hash(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def create_or_version_document(
    db: Session,
    *,
    filename: str,
    total_pages: int,
    empty_pages: int,
    status: str,
    file_hash: str | None = None,
    document_id: str | None = None,
    user_id: str | None = None,
) -> tuple[DocumentRecord, DocumentVersionRecord, bool]:
    """Create a new document (v1) or append a new version without deleting old ones.

    Returns ``(document, version, is_new_version)``.
    """
    is_new_version = False

    if document_id:
        doc = db.get(DocumentRecord, document_id)
        if doc is None:
            raise LookupError(f"Document '{document_id}' not found.")
        if user_id is not None and doc.user_id is not None and doc.user_id != user_id:
            raise PermissionError("Not authorized to add a version to this document.")
        version_number = doc.latest_version + 1
        doc.latest_version = version_number
        doc.source = filename
        is_new_version = True
    else:
        doc = DocumentRecord(
            id=str(uuid.uuid4()),
            source=filename,
            user_id=user_id,
            latest_version=1,
        )
        db.add(doc)
        version_number = 1

    version = DocumentVersionRecord(
        id=str(uuid.uuid4()),
        document_id=doc.id,
        version_number=version_number,
        file_hash=file_hash,
        total_pages=total_pages,
        empty_pages=empty_pages,
        status=status,
    )
    db.add(version)
    db.flush()
    return doc, version, is_new_version


def save_chunks(
    db: Session,
    *,
    document: DocumentRecord,
    version: DocumentVersionRecord,
    chunks: list[Document],
) -> list[ChunkRecord]:
    """Persist chunk records with page numbers, bounding boxes, and section headings."""
    records: list[ChunkRecord] = []
    for chunk in chunks:
        meta = dict(chunk.metadata or {})
        bboxes = meta.get("bboxes") or []
        record = ChunkRecord(
            id=str(meta["chunk_id"]),
            document_id=document.id,
            version_id=version.id,
            version_number=version.version_number,
            chunk_index=int(meta.get("chunk_index", 0)),
            total_chunks=int(meta.get("total_chunks", len(chunks))),
            page_number=meta.get("page") if isinstance(meta.get("page"), int) else None,
            section_heading=(
                str(meta["section_heading"])[:512]
                if meta.get("section_heading")
                else None
            ),
            bboxes_json=json.dumps(bboxes),
            content=chunk.page_content,
            token_count=int(meta.get("token_count", 0)),
            exceeds_token_limit=bool(meta.get("exceeds_token_limit", False)),
        )
        db.add(record)
        records.append(record)

    db.flush()
    return records


def get_latest_version_map(
    db: Session,
    *,
    user_id: str | None = None,
) -> dict[str, int]:
    """Return mapping of ``{document_id: latest_version}`` for cache keys and filtering."""
    stmt = select(DocumentRecord)
    if user_id is not None:
        stmt = stmt.where(
            (DocumentRecord.user_id == user_id) | (DocumentRecord.user_id.is_(None))
        )
    docs = db.scalars(stmt).all()
    return {doc.id: doc.latest_version for doc in docs}


def list_document_versions(
    db: Session,
    document_id: str,
    *,
    user_id: str | None = None,
) -> list[DocumentVersionRecord]:
    doc = db.get(DocumentRecord, document_id)
    if doc is None:
        return []
    if user_id is not None and doc.user_id is not None and doc.user_id != user_id:
        return []
    stmt = (
        select(DocumentVersionRecord)
        .where(DocumentVersionRecord.document_id == document_id)
        .order_by(DocumentVersionRecord.version_number.asc())
    )
    return list(db.scalars(stmt).all())


def record_answer(
    db: Session,
    *,
    question: str,
    answer: str,
    conversation_id: str | None = None,
    user_id: str | None = None,
    model: str | None = None,
    version_snapshot: dict[str, Any] | None = None,
) -> AnswerRecord:
    record = AnswerRecord(
        id=str(uuid.uuid4()),
        question=question,
        answer=answer,
        conversation_id=conversation_id,
        user_id=user_id,
        model=model,
        version_snapshot_json=json.dumps(version_snapshot or {}),
    )
    db.add(record)
    db.commit()
    db.refresh(record)
    return record


def delete_document_records(
    db: Session,
    document_id: str,
) -> dict[str, int]:
    """Delete a document's DB rows while preserving saved answers as stale.

    Explicit policy for saved answers on document deletion:
    - Saved answers citing the deleted document are KEPT in history (not deleted).
    - They are marked ``freshness_status='stale'`` with
      ``staleness_reason='Source document was deleted.'``.
    - Related ``version_comparisons`` and ``document_conflicts`` rows are deleted.
    - ``documents`` row deletion cascades to ``document_versions`` and ``chunks``.
    """
    now = datetime.now(timezone.utc)
    affected_answer_ids = {
        row[0]
        for row in db.execute(
            select(ClaimRecord.answer_id)
            .join(ClaimEvidenceRecord, ClaimEvidenceRecord.claim_id == ClaimRecord.id)
            .where(ClaimEvidenceRecord.document_id == document_id)
        ).all()
    }

    answers_marked_stale = 0
    for answer_id in affected_answer_ids:
        ans = db.get(AnswerRecord, answer_id)
        if ans is not None:
            ans.freshness_status = "stale"
            ans.staleness_reason = "Source document was deleted."
            ans.last_checked_at = now
            answers_marked_stale += 1

    comparisons_deleted = db.execute(
        delete(VersionComparisonRecord).where(
            VersionComparisonRecord.document_id == document_id
        )
    ).rowcount or 0

    conflicts_deleted = db.execute(
        delete(DocumentConflictRecord).where(
            or_(
                DocumentConflictRecord.source_document_id == document_id,
                DocumentConflictRecord.target_document_id == document_id,
            )
        )
    ).rowcount or 0

    doc = db.get(DocumentRecord, document_id)
    doc_deleted = 0
    if doc is not None:
        db.delete(doc)
        doc_deleted = 1

    db.commit()
    return {
        "documents_deleted": doc_deleted,
        "comparisons_deleted": int(comparisons_deleted),
        "conflicts_deleted": int(conflicts_deleted),
        "answers_marked_stale": answers_marked_stale,
    }
