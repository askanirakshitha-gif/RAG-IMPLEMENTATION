import json
import logging
import uuid
from datetime import datetime, timezone
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from rag_app.config import Settings, get_settings
from rag_app.db.models import (
    AnswerRecord,
    ChunkRecord,
    ClaimEvidenceRecord,
    ClaimRecord,
)
from rag_app.db.session import get_session_factory, init_db
from rag_app.services.claim_verification import (
    classify_claim_scores,
    fact_check_claim,
    get_nli_verifier,
)
from rag_app.services.version_diff import (
    compare_document_versions,
    find_affected_answers,
)

logger = logging.getLogger(__name__)


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def reverify_affected_answers(
    *,
    document_id: str,
    new_version: int,
    database_url: str | None = None,
    nli_verifier: Any | None = None,
    settings: Settings | None = None,
) -> dict[str, Any]:
    """Idempotent job: diff document versions and re-verify affected saved answers."""
    active_settings = settings or get_settings()
    resolved_db_url = database_url or active_settings.database_url
    init_db(resolved_db_url)
    session_factory = get_session_factory(resolved_db_url)

    verifier = nli_verifier or get_nli_verifier(active_settings.nli_model)
    entail_thresh = active_settings.nli_entailment_threshold
    contra_thresh = active_settings.nli_contradiction_threshold

    updated_answers: list[dict[str, str]] = []

    with session_factory() as db:
        diff = compare_document_versions(
            db, document_id=document_id, new_version=new_version
        )
        affected_map = find_affected_answers(db, diff)
        if not affected_map:
            return {
                "document_id": document_id,
                "new_version": new_version,
                "checked": 0,
                "updated": [],
            }

        latest_chunks = list(
            db.scalars(
                select(ChunkRecord)
                .where(
                    ChunkRecord.document_id == document_id,
                    ChunkRecord.version_number == new_version,
                )
                .order_by(ChunkRecord.chunk_index.asc())
            ).all()
        )

        for answer_id, reason_hint in affected_map.items():
            answer = db.get(AnswerRecord, answer_id)
            if answer is None:
                continue

            claims = list(
                db.scalars(
                    select(ClaimRecord).where(ClaimRecord.answer_id == answer.id)
                ).all()
            )

            # Retry-safe: if an answer has no saved claims, flag according to diff reason.
            if not claims:
                if reason_hint == "cited_evidence_removed":
                    status = "stale"
                    reason = f"Cited evidence was removed in document version v{new_version}."
                else:
                    status = "needs_review"
                    reason = (
                        f"New matching content was added in document version v{new_version}."
                        if reason_hint == "new_matching_content_added"
                        else f"Document updated to v{new_version}; answer has no claims to re-verify."
                    )
                answer.freshness_status = status
                answer.staleness_reason = reason
                answer.last_checked_at = _utcnow()
                updated_answers.append(
                    {"answer_id": answer.id, "status": status, "reason": reason}
                )
                continue

            contradicted_reasons: list[str] = []
            not_found_count = 0
            unverified_count = 0

            for claim in claims:
                if not latest_chunks:
                    claim.status = "not_found"
                    not_found_count += 1
                    continue

                try:
                    pairs = [(c.content, claim.claim_text) for c in latest_chunks]
                    if hasattr(verifier, "score_pairs"):
                        all_scores = verifier.score_pairs(pairs)
                    else:
                        all_scores = [
                            verifier.score_pair(premise=p, hypothesis=h)
                            for p, h in pairs
                        ]

                    best_status = "not_found"
                    best_score = -1.0
                    best_chunk: ChunkRecord | None = None
                    best_notes: list[str] = []
                    priority = {"contradicted": 3, "supported": 2, "not_found": 1}

                    for chunk, scores in zip(latest_chunks, all_scores):
                        fc = fact_check_claim(claim.claim_text, chunk.content)
                        st = classify_claim_scores(
                            scores,
                            fc,
                            entailment_threshold=entail_thresh,
                            contradiction_threshold=contra_thresh,
                        )
                        sc = (
                            scores["contradiction"]
                            if st == "contradicted"
                            else scores["entailment"]
                        )
                        if priority[st] > priority[best_status] or (
                            priority[st] == priority[best_status] and sc > best_score
                        ):
                            best_status = st
                            best_score = sc
                            best_chunk = chunk
                            best_notes = fc.details

                    claim.status = best_status

                    # Replace existing evidence for this claim cleanly (idempotent on retry).
                    existing_ev = list(
                        db.scalars(
                            select(ClaimEvidenceRecord).where(
                                ClaimEvidenceRecord.claim_id == claim.id
                            )
                        ).all()
                    )
                    for ev in existing_ev:
                        db.delete(ev)
                    db.flush()

                    if best_chunk is not None:
                        db.add(
                            ClaimEvidenceRecord(
                                id=str(uuid.uuid4()),
                                claim_id=claim.id,
                                chunk_id=best_chunk.id,
                                document_id=best_chunk.document_id,
                                version_number=best_chunk.version_number,
                                page_number=best_chunk.page_number,
                                bboxes_json=best_chunk.bboxes_json,
                                quote=best_chunk.content[:300],
                                score=round(max(best_score, 0.0), 4),
                            )
                        )

                    if best_status == "contradicted":
                        note = "; ".join(best_notes) if best_notes else f"Contradicted by v{new_version}"
                        contradicted_reasons.append(f"'{claim.claim_text}': {note}")
                    elif best_status == "not_found":
                        not_found_count += 1
                except Exception as exc:
                    logger.warning("Re-verification error for claim %s: %s", claim.id, exc)
                    claim.status = "unverified"
                    unverified_count += 1

            if contradicted_reasons:
                answer.freshness_status = "stale"
                answer.staleness_reason = (
                    f"Contradicted by document version v{new_version}: "
                    + " | ".join(contradicted_reasons)
                )
            elif reason_hint == "cited_evidence_removed" and not_found_count > 0:
                answer.freshness_status = "stale"
                answer.staleness_reason = (
                    f"Cited evidence was removed in document version v{new_version}."
                )
            elif unverified_count > 0:
                answer.freshness_status = "needs_review"
                answer.staleness_reason = (
                    f"Could not verify {unverified_count} claim(s) against v{new_version}."
                )
            elif not_found_count > 0:
                answer.freshness_status = "needs_review"
                answer.staleness_reason = (
                    f"{not_found_count} claim(s) not clearly supported by v{new_version}."
                )
            elif reason_hint == "new_matching_content_added":
                answer.freshness_status = "needs_review"
                answer.staleness_reason = (
                    f"New matching content was added in document version v{new_version}."
                )
            else:
                answer.freshness_status = "valid"
                answer.staleness_reason = (
                    f"All claims remain supported in document version v{new_version}."
                )

            answer.last_checked_at = _utcnow()
            updated_answers.append(
                {
                    "answer_id": answer.id,
                    "status": answer.freshness_status,
                    "reason": answer.staleness_reason,
                }
            )

        db.commit()

    return {
        "document_id": document_id,
        "new_version": new_version,
        "checked": len(updated_answers),
        "updated": updated_answers,
    }


def enqueue_reverification_job(
    *,
    document_id: str,
    new_version: int,
    database_url: str | None = None,
    settings: Settings | None = None,
    redis_conn: Any | None = None,
    is_async: bool = True,
    nli_verifier: Any | None = None,
) -> dict[str, Any]:
    """Enqueue an idempotent RQ job for answer re-verification.

    Falls back to inline execution if Redis is unavailable locally so uploads
    still detect stale answers on machines without a running Redis server.
    """
    active_settings = settings or get_settings()
    job_id = f"reverify-{document_id}-v{new_version}"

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
                reverify_affected_answers,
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
                "Redis/RQ unavailable (%s); running re-verification inline.", exc
            )

    result = reverify_affected_answers(
        document_id=document_id,
        new_version=new_version,
        database_url=database_url or active_settings.database_url,
        nli_verifier=nli_verifier,
        settings=active_settings,
    )
    return {"mode": "inline", "job_id": job_id, "result": result}
