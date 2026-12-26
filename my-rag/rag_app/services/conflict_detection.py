import json
import logging
import re
import uuid
from datetime import datetime, timezone
from typing import Any

import numpy as np
from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from rag_app.config import Settings, get_settings
from rag_app.db.models import (
    ChunkRecord,
    DocumentConflictRecord,
    DocumentRecord,
    VersionComparisonRecord,
)
from rag_app.db.session import get_session_factory, init_db
from rag_app.services.answer_freshness import enqueue_reverification_job
from rag_app.services.claim_verification import (
    _NUMBER_PATTERN,
    _extract_dates,
    _normalize_number,
    fact_check_claim,
    get_nli_verifier,
)

logger = logging.getLogger(__name__)

_OBLIGATION_PATTERN = re.compile(
    r"\b(must not|shall not|may not|cannot|must|shall|may|required|prohibited|mandatory|optional)\b",
    re.IGNORECASE,
)


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip().lower())


def _extract_numbers(text: str) -> set[str]:
    return {_normalize_number(n) for n in _NUMBER_PATTERN.findall(text or "")}


def _extract_obligations(text: str) -> set[str]:
    return {m.lower() for m in _OBLIGATION_PATTERN.findall(text or "")}


def detect_change_flags(old_text: str, new_text: str) -> dict[str, list[str]]:
    """Flag changed numbers, dates, and obligation words between two passages."""
    old_nums = _extract_numbers(old_text)
    new_nums = _extract_numbers(new_text)
    changed_numbers = sorted(old_nums ^ new_nums)

    old_dates = _extract_dates(old_text)
    new_dates = _extract_dates(new_text)
    changed_dates = sorted(old_dates ^ new_dates)

    old_obl = _extract_obligations(old_text)
    new_obl = _extract_obligations(new_text)
    changed_obligations = sorted(old_obl ^ new_obl)

    return {
        "changed_numbers": changed_numbers,
        "changed_dates": changed_dates,
        "changed_obligations": changed_obligations,
    }


def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom == 0.0:
        return 0.0
    return float(np.dot(a, b) / denom)


def _default_embed_texts(texts: list[str], model_name: str) -> np.ndarray:
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(model_name)
    vecs = model.encode(texts, normalize_embeddings=True)
    return np.asarray(vecs, dtype=np.float32)


def _safe_embed(
    texts: list[str],
    *,
    embedder: Any | None,
    model_name: str,
) -> np.ndarray | None:
    if not texts:
        return None
    try:
        if embedder is not None:
            vecs = embedder(texts)
            return np.asarray(vecs, dtype=np.float32)
        return _default_embed_texts(texts, model_name)
    except Exception as exc:
        logger.warning("Embedding alignment fallback to heading/text matching (%s)", exc)
        return None


def _lexical_similarity(a: str, b: str) -> float:
    ta = set(re.findall(r"[a-z0-9]+", (a or "").lower()))
    tb = set(re.findall(r"[a-z0-9]+", (b or "").lower()))
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


def align_version_chunks(
    old_chunks: list[ChunkRecord],
    new_chunks: list[ChunkRecord],
    *,
    embedder: Any | None = None,
    model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
    similarity_threshold: float = 0.55,
) -> list[dict[str, Any]]:
    """Align old and new chunks by section heading and embedding similarity."""
    if not old_chunks and not new_chunks:
        return []

    old_vecs = _safe_embed(
        [c.content for c in old_chunks], embedder=embedder, model_name=model_name
    )
    new_vecs = _safe_embed(
        [c.content for c in new_chunks], embedder=embedder, model_name=model_name
    )

    matched_old: set[int] = set()
    matched_new: set[int] = set()
    aligned: list[dict[str, Any]] = []

    def pair_score(i: int, j: int) -> float:
        old_c, new_c = old_chunks[i], new_chunks[j]
        heading_match = (
            bool(old_c.section_heading)
            and bool(new_c.section_heading)
            and _normalize(old_c.section_heading) == _normalize(new_c.section_heading)
        )
        if old_vecs is not None and new_vecs is not None:
            sim = _cosine_similarity(old_vecs[i], new_vecs[j])
        else:
            sim = _lexical_similarity(old_c.content, new_c.content)
        return min(1.0, sim + (0.2 if heading_match else 0.0))

    # Build candidate pairs above threshold, match greedily by highest score.
    candidates: list[tuple[float, int, int]] = []
    for i in range(len(old_chunks)):
        for j in range(len(new_chunks)):
            score = pair_score(i, j)
            if score >= similarity_threshold:
                candidates.append((score, i, j))
    candidates.sort(key=lambda item: item[0], reverse=True)

    for score, i, j in candidates:
        if i in matched_old or j in matched_new:
            continue
        matched_old.add(i)
        matched_new.add(j)
        old_c, new_c = old_chunks[i], new_chunks[j]
        if _normalize(old_c.content) == _normalize(new_c.content):
            continue  # Unchanged section
        flags = detect_change_flags(old_c.content, new_c.content)
        aligned.append(
            {
                "change_type": "modified",
                "section_heading": new_c.section_heading or old_c.section_heading,
                "old_chunk": old_c,
                "new_chunk": new_c,
                "similarity_score": round(score, 4),
                **flags,
            }
        )

    for i, old_c in enumerate(old_chunks):
        if i not in matched_old:
            flags = detect_change_flags(old_c.content, "")
            aligned.append(
                {
                    "change_type": "removed",
                    "section_heading": old_c.section_heading,
                    "old_chunk": old_c,
                    "new_chunk": None,
                    "similarity_score": None,
                    **flags,
                }
            )

    for j, new_c in enumerate(new_chunks):
        if j not in matched_new:
            flags = detect_change_flags("", new_c.content)
            aligned.append(
                {
                    "change_type": "added",
                    "section_heading": new_c.section_heading,
                    "old_chunk": None,
                    "new_chunk": new_c,
                    "similarity_score": None,
                    **flags,
                }
            )

    return aligned


def detect_cross_document_conflicts(
    db: Session,
    *,
    source_doc: DocumentRecord,
    new_version: int,
    new_chunks: list[ChunkRecord],
    nli_verifier: Any | None = None,
    embedder: Any | None = None,
    settings: Settings | None = None,
) -> list[DocumentConflictRecord]:
    """Compare new chunks against latest-version chunks in OTHER documents."""
    active_settings = settings or get_settings()
    if not new_chunks:
        return []

    other_docs_stmt = select(DocumentRecord).where(DocumentRecord.id != source_doc.id)
    if source_doc.user_id is not None:
        other_docs_stmt = other_docs_stmt.where(
            (DocumentRecord.user_id == source_doc.user_id)
            | (DocumentRecord.user_id.is_(None))
        )
    other_docs = {d.id: d for d in db.scalars(other_docs_stmt).all()}
    if not other_docs:
        return []

    other_chunks: list[ChunkRecord] = []
    for doc_id, doc in other_docs.items():
        chunks = list(
            db.scalars(
                select(ChunkRecord).where(
                    ChunkRecord.document_id == doc_id,
                    ChunkRecord.version_number == doc.latest_version,
                )
            ).all()
        )
        other_chunks.extend(chunks)
    if not other_chunks:
        return []

    new_vecs = _safe_embed(
        [c.content for c in new_chunks],
        embedder=embedder,
        model_name=active_settings.embedding_model,
    )
    other_vecs = _safe_embed(
        [c.content for c in other_chunks],
        embedder=embedder,
        model_name=active_settings.embedding_model,
    )

    verifier = nli_verifier or get_nli_verifier(active_settings.nli_model)
    contra_threshold = active_settings.nli_contradiction_threshold

    # Clear prior pending conflicts for this exact source document/version (idempotent).
    db.execute(
        delete(DocumentConflictRecord).where(
            DocumentConflictRecord.source_document_id == source_doc.id,
            DocumentConflictRecord.source_version == new_version,
            DocumentConflictRecord.status == "pending",
        )
    )
    db.flush()

    saved_conflicts: list[DocumentConflictRecord] = []

    for i, src_chunk in enumerate(new_chunks):
        scored_targets: list[tuple[float, ChunkRecord]] = []
        for j, tgt_chunk in enumerate(other_chunks):
            if new_vecs is not None and other_vecs is not None:
                sim = _cosine_similarity(new_vecs[i], other_vecs[j])
            else:
                sim = _lexical_similarity(src_chunk.content, tgt_chunk.content)
            if sim >= 0.45:
                scored_targets.append((sim, tgt_chunk))
        scored_targets.sort(key=lambda item: item[0], reverse=True)

        for _, tgt_chunk in scored_targets[:3]:
            try:
                scores = verifier.score_pair(
                    premise=tgt_chunk.content,
                    hypothesis=src_chunk.content,
                )
            except Exception as exc:
                logger.warning("Conflict NLI check skipped (%s)", exc)
                continue

            fc = fact_check_claim(src_chunk.content, tgt_chunk.content)
            contra_score = float(scores.get("contradiction", 0.0))

            if contra_score >= contra_threshold or (
                fc.numbers_mismatch and contra_score >= 0.25
            ):
                reasons: list[str] = []
                if contra_score >= contra_threshold:
                    reasons.append(f"NLI contradiction score {contra_score:.2f}")
                if fc.details:
                    reasons.extend(fc.details)

                tgt_doc = other_docs[tgt_chunk.document_id]
                record = DocumentConflictRecord(
                    id=str(uuid.uuid4()),
                    label="possible_conflict",
                    status="pending",
                    source_document_id=source_doc.id,
                    source_name=source_doc.source,
                    source_version=new_version,
                    source_chunk_id=src_chunk.id,
                    source_page=src_chunk.page_number,
                    source_text=src_chunk.content,
                    target_document_id=tgt_doc.id,
                    target_name=tgt_doc.source,
                    target_version=tgt_chunk.version_number,
                    target_chunk_id=tgt_chunk.id,
                    target_page=tgt_chunk.page_number,
                    target_text=tgt_chunk.content,
                    nli_contradiction_score=round(contra_score, 4),
                    number_mismatch=fc.numbers_mismatch,
                    reason="; ".join(reasons) or "Possible conflict detected.",
                )
                db.add(record)
                saved_conflicts.append(record)

    db.flush()
    return saved_conflicts


def run_version_comparison_and_conflicts(
    *,
    document_id: str,
    new_version: int,
    database_url: str | None = None,
    embedder: Any | None = None,
    nli_verifier: Any | None = None,
    settings: Settings | None = None,
    chain_freshness: bool = True,
) -> dict[str, Any]:
    """Idempotent job: align v(n-1)/v(n), detect cross-document conflicts, chain freshness."""
    active_settings = settings or get_settings()
    resolved_db_url = database_url or active_settings.database_url
    init_db(resolved_db_url)
    sf = get_session_factory(resolved_db_url)

    old_version = new_version - 1
    comparisons_saved = 0
    conflicts_saved = 0

    with sf() as db:
        doc = db.get(DocumentRecord, document_id)
        if doc is None:
            return {"comparisons": 0, "conflicts": 0}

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

        # Idempotent replacement for this (document_id, old_version, new_version).
        db.execute(
            delete(VersionComparisonRecord).where(
                VersionComparisonRecord.document_id == document_id,
                VersionComparisonRecord.old_version == old_version,
                VersionComparisonRecord.new_version == new_version,
            )
        )
        db.flush()

        aligned = align_version_chunks(
            old_chunks,
            new_chunks,
            embedder=embedder,
            model_name=active_settings.embedding_model,
        )
        for item in aligned:
            old_c = item["old_chunk"]
            new_c = item["new_chunk"]
            db.add(
                VersionComparisonRecord(
                    id=str(uuid.uuid4()),
                    document_id=document_id,
                    old_version=old_version,
                    new_version=new_version,
                    change_type=item["change_type"],
                    section_heading=item["section_heading"],
                    old_chunk_id=old_c.id if old_c else None,
                    new_chunk_id=new_c.id if new_c else None,
                    old_page=old_c.page_number if old_c else None,
                    new_page=new_c.page_number if new_c else None,
                    old_text=old_c.content if old_c else None,
                    new_text=new_c.content if new_c else None,
                    similarity_score=item["similarity_score"],
                    changed_numbers_json=json.dumps(item["changed_numbers"]),
                    changed_dates_json=json.dumps(item["changed_dates"]),
                    changed_obligations_json=json.dumps(item["changed_obligations"]),
                )
            )
            comparisons_saved += 1

        conflicts = detect_cross_document_conflicts(
            db,
            source_doc=doc,
            new_version=new_version,
            new_chunks=new_chunks,
            nli_verifier=nli_verifier,
            embedder=embedder,
            settings=active_settings,
        )
        conflicts_saved = len(conflicts)
        db.commit()

    if chain_freshness:
        enqueue_reverification_job(
            document_id=document_id,
            new_version=new_version,
            database_url=resolved_db_url,
            settings=active_settings,
            nli_verifier=nli_verifier,
        )

    return {
        "document_id": document_id,
        "old_version": old_version,
        "new_version": new_version,
        "comparisons": comparisons_saved,
        "conflicts": conflicts_saved,
    }


def enqueue_comparison_job(
    *,
    document_id: str,
    new_version: int,
    database_url: str | None = None,
    settings: Settings | None = None,
    redis_conn: Any | None = None,
    is_async: bool = True,
    embedder: Any | None = None,
    nli_verifier: Any | None = None,
) -> dict[str, Any]:
    """Enqueue an idempotent RQ job for version comparison + conflict detection."""
    active_settings = settings or get_settings()
    job_id = f"compare-{document_id}-v{new_version}"

    if active_settings.rq_enabled:
        try:
            from redis import Redis
            from rq import Queue

            conn = redis_conn or Redis.from_url(
                active_settings.redis_url,
                socket_connect_timeout=1.5,
                socket_timeout=1.5,
            )
            if redis_conn is None:
                conn.ping()

            queue = Queue(
                name=active_settings.rq_queue_name,
                connection=conn,
                is_async=is_async,
            )
            job = queue.enqueue(
                run_version_comparison_and_conflicts,
                kwargs={
                    "document_id": document_id,
                    "new_version": new_version,
                    "database_url": database_url or active_settings.database_url,
                },
                job_id=job_id,
                retry=None,
            )
            return {"mode": "rq", "job_id": job.id, "status": job.get_status()}
        except Exception as exc:
            logger.warning(
                "Redis/RQ unavailable (%s); running comparison job inline.", exc
            )

    result = run_version_comparison_and_conflicts(
        document_id=document_id,
        new_version=new_version,
        database_url=database_url or active_settings.database_url,
        embedder=embedder,
        nli_verifier=nli_verifier,
        settings=active_settings,
    )
    return {"mode": "inline", "job_id": job_id, "result": result}


def review_conflict(
    db: Session,
    *,
    conflict_id: str,
    status: str,
    user_id: str | None = None,
) -> DocumentConflictRecord:
    if status not in {"confirmed", "dismissed"}:
        raise ValueError("status must be 'confirmed' or 'dismissed'.")

    record = db.get(DocumentConflictRecord, conflict_id.strip())
    if record is None:
        raise LookupError("Conflict not found.")

    if user_id is not None:
        src_doc = db.get(DocumentRecord, record.source_document_id)
        if src_doc is not None and src_doc.user_id is not None and src_doc.user_id != user_id:
            raise PermissionError("Not authorized to review this conflict.")

    record.status = status
    record.reviewed_at = _utcnow()
    db.commit()
    db.refresh(record)
    return record
