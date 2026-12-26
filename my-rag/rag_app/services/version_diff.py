import re
from dataclasses import dataclass, field

from sqlalchemy import select
from sqlalchemy.orm import Session

from rag_app.db.models import (
    AnswerRecord,
    ChunkRecord,
    ClaimEvidenceRecord,
    ClaimRecord,
)

_STOP_WORDS = {
    "the", "and", "for", "with", "that", "this", "from", "are", "was", "were",
    "have", "has", "had", "not", "but", "what", "when", "where", "which", "who",
    "how", "does", "did", "can", "will", "about", "into", "your", "our", "its",
}


def _normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip().lower())


def _topic_tokens(text: str) -> set[str]:
    words = re.findall(r"[a-z0-9]+", (text or "").lower())
    return {w for w in words if len(w) >= 3 and w not in _STOP_WORDS}


@dataclass
class VersionDiff:
    document_id: str
    old_version: int | None
    new_version: int
    modified_chunk_ids: set[str] = field(default_factory=set)
    removed_chunk_ids: set[str] = field(default_factory=set)
    added_chunks: list[ChunkRecord] = field(default_factory=list)
    new_chunks: list[ChunkRecord] = field(default_factory=list)


def compare_document_versions(
    db: Session,
    *,
    document_id: str,
    new_version: int,
) -> VersionDiff:
    """Compare chunks of ``new_version`` against ``new_version - 1``."""
    old_version = new_version - 1 if new_version > 1 else None
    new_chunks = list(
        db.scalars(
            select(ChunkRecord)
            .where(
                ChunkRecord.document_id == document_id,
                ChunkRecord.version_number == new_version,
            )
            .order_by(ChunkRecord.chunk_index.asc())
        ).all()
    )

    if old_version is None:
        return VersionDiff(
            document_id=document_id,
            old_version=None,
            new_version=new_version,
            added_chunks=list(new_chunks),
            new_chunks=list(new_chunks),
        )

    old_chunks = list(
        db.scalars(
            select(ChunkRecord)
            .where(
                ChunkRecord.document_id == document_id,
                ChunkRecord.version_number == old_version,
            )
            .order_by(ChunkRecord.chunk_index.asc())
        ).all()
    )

    old_by_idx = {c.chunk_index: c for c in old_chunks}
    new_by_idx = {c.chunk_index: c for c in new_chunks}
    old_texts = {_normalize_text(c.content) for c in old_chunks}

    modified_chunk_ids: set[str] = set()
    removed_chunk_ids: set[str] = set()
    added_chunks: list[ChunkRecord] = []

    for idx, old_c in old_by_idx.items():
        new_c = new_by_idx.get(idx)
        if new_c is None:
            removed_chunk_ids.add(old_c.id)
        elif _normalize_text(old_c.content) != _normalize_text(new_c.content):
            modified_chunk_ids.add(old_c.id)

    for idx, new_c in new_by_idx.items():
        if idx not in old_by_idx and _normalize_text(new_c.content) not in old_texts:
            added_chunks.append(new_c)

    return VersionDiff(
        document_id=document_id,
        old_version=old_version,
        new_version=new_version,
        modified_chunk_ids=modified_chunk_ids,
        removed_chunk_ids=removed_chunk_ids,
        added_chunks=added_chunks,
        new_chunks=list(new_chunks),
    )


def find_affected_answers(
    db: Session,
    diff: VersionDiff,
) -> dict[str, str]:
    """Return ``{answer_id: reason_hint}`` for answers impacted by ``diff``."""
    affected: dict[str, str] = {}

    # 1. Answers citing modified or removed evidence chunks from this document.
    changed_ids = diff.modified_chunk_ids | diff.removed_chunk_ids
    if changed_ids:
        rows = db.execute(
            select(ClaimRecord.answer_id, ClaimEvidenceRecord.chunk_id)
            .join(ClaimEvidenceRecord, ClaimEvidenceRecord.claim_id == ClaimRecord.id)
            .where(ClaimEvidenceRecord.chunk_id.in_(changed_ids))
        ).all()
        for answer_id, chunk_id in rows:
            if chunk_id in diff.removed_chunk_ids:
                affected[answer_id] = "cited_evidence_removed"
            elif answer_id not in affected:
                affected[answer_id] = "cited_evidence_modified"

    # Also match answers citing any older version chunk of this document when diff modified content.
    if diff.old_version is not None and (diff.modified_chunk_ids or diff.removed_chunk_ids):
        doc_rows = db.execute(
            select(ClaimRecord.answer_id)
            .join(ClaimEvidenceRecord, ClaimEvidenceRecord.claim_id == ClaimRecord.id)
            .where(
                ClaimEvidenceRecord.document_id == diff.document_id,
                ClaimEvidenceRecord.version_number < diff.new_version,
            )
        ).all()
        for (answer_id,) in doc_rows:
            affected.setdefault(answer_id, "cited_evidence_modified")

    # 2. Answers whose question/answer topic overlaps newly added text.
    if diff.added_chunks:
        added_tokens: set[str] = set()
        for chunk in diff.added_chunks:
            added_tokens |= _topic_tokens(chunk.content)
        if added_tokens:
            answers = db.scalars(
                select(AnswerRecord).where(
                    AnswerRecord.superseded_by_answer_id.is_(None)
                )
            ).all()
            for ans in answers:
                if ans.id in affected:
                    continue
                ans_tokens = _topic_tokens(ans.question) | _topic_tokens(ans.answer)
                overlap = ans_tokens & added_tokens
                if len(overlap) >= 2:
                    affected[ans.id] = "new_matching_content_added"

    return affected
