import json
from collections.abc import Iterator
from typing import Any

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import StreamingResponse
from sqlalchemy import select
from sqlalchemy.orm import Session

from rag_app.api.deps import (
    get_app_cache,
    get_app_db,
    get_app_llm,
    get_app_settings,
    get_app_vector_store,
    get_current_user,
)
from rag_app.api.schemas import (
    AnswerHistoryItem,
    AnswerListResponse,
    QueryRequest,
    QueryResponse,
    RegenerateAnswerResponse,
    SourceCitationResponse,
    VerifiedClaimResponse,
)
from rag_app.cache.base import BaseCache
from rag_app.config import Settings
from rag_app.core.generation import (
    RAGError,
    _build_messages,
    _extract_text_content,
    answer_question,
    build_context_and_citations,
)
from rag_app.db.models import AnswerRecord, DocumentRecord
from rag_app.services.claim_verification import verify_claims
from rag_app.services.document_service import record_answer
from rag_app.vectorstores.base import BaseVectorStore

router = APIRouter(prefix="/api", tags=["query"])


def _sse_event(event: str, payload: Any) -> str:
    return f"event: {event}\ndata: {json.dumps(payload)}\n\n"


def _allowed_doc_ids(db: Session, current_user: str | None) -> set[str] | None:
    if current_user is None:
        return None
    return {
        d.id
        for d in db.scalars(
            select(DocumentRecord).where(DocumentRecord.user_id == current_user)
        ).all()
    }


def _filter_docs_for_user(docs: list, allowed_ids: set[str] | None) -> list:
    if allowed_ids is None:
        return docs
    return [
        doc
        for doc in docs
        if str((getattr(doc, "metadata", None) or {}).get("document_id") or "")
        in allowed_ids
    ]


@router.post("/query", response_model=QueryResponse)
async def query_documents(
    payload: QueryRequest,
    settings: Settings = Depends(get_app_settings),
    vector_store: BaseVectorStore = Depends(get_app_vector_store),
    llm: Any = Depends(get_app_llm),
    db: Session = Depends(get_app_db),
    cache: BaseCache = Depends(get_app_cache),
    current_user: str | None = Depends(get_current_user),
) -> QueryResponse:
    # Enforce document-level isolation when authenticated.
    allowed_ids = _allowed_doc_ids(db, current_user)
    if allowed_ids is not None and not allowed_ids:
        return QueryResponse(
            question=payload.question.strip(),
            answer="I could not find any relevant information in the uploaded documents.",
            sources=[],
            retrieved_chunk_count=0,
            conversation_id=payload.conversation_id,
            metadata={"user_id": current_user},
        )

    try:
        rag_result = answer_question(
            question=payload.question,
            top_k=payload.top_k,
            settings=settings,
            vector_store=vector_store,
            llm=llm,
            conversation_id=payload.conversation_id,
            user_id=current_user,
            cache=cache,
            db_session=db,
        )
    except RAGError as exc:
        if exc.code in {
            "empty_question",
            "invalid_top_k",
            "invalid_vector_store",
            "empty_index",
        }:
            raise HTTPException(status_code=400, detail=exc.message) from exc
        if exc.code in {"llm_error", "llm_init_error"}:
            raise HTTPException(
                status_code=502,
                detail="LLM service failed to generate an answer. Please try again later.",
            ) from exc
        raise HTTPException(
            status_code=500,
            detail="Failed to process query.",
        ) from exc

    filtered_sources = [
        SourceCitationResponse(**citation.model_dump())
        for citation in rag_result.sources
        if allowed_ids is None or (citation.document_id in allowed_ids)
    ]

    return QueryResponse(
        question=rag_result.question,
        answer=rag_result.answer,
        sources=filtered_sources,
        retrieved_chunk_count=len(filtered_sources),
        conversation_id=payload.conversation_id,
        metadata=rag_result.metadata,
    )


@router.post("/query/stream")
async def query_documents_stream(
    payload: QueryRequest,
    settings: Settings = Depends(get_app_settings),
    vector_store: BaseVectorStore = Depends(get_app_vector_store),
    llm: Any = Depends(get_app_llm),
    db: Session = Depends(get_app_db),
    current_user: str | None = Depends(get_current_user),
) -> StreamingResponse:
    question = (payload.question or "").strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    resolved_top_k = payload.top_k or settings.top_k
    if resolved_top_k <= 0:
        raise HTTPException(status_code=400, detail="top_k must be greater than zero.")

    allowed_ids = _allowed_doc_ids(db, current_user)
    try:
        search_kwargs: dict[str, Any] = {"top_k": resolved_top_k}
        if hasattr(vector_store, "get_version_map"):
            search_kwargs["latest_only"] = True
        retrieved_docs = vector_store.similarity_search(question, **search_kwargs)
        retrieved_docs = _filter_docs_for_user(retrieved_docs, allowed_ids)
    except RuntimeError as exc:
        raise HTTPException(
            status_code=400,
            detail="No documents are indexed yet. Upload and index documents before asking questions.",
        ) from exc

    active_versions = (
        vector_store.get_version_map()
        if hasattr(vector_store, "get_version_map")
        else {}
    )
    context, citations = build_context_and_citations(retrieved_docs)
    citation_dicts = [c.model_dump() for c in citations]

    def event_stream() -> Iterator[str]:
        yield _sse_event(
            "sources",
            {
                "sources": citation_dicts,
                "retrieved_chunk_count": len(retrieved_docs),
            },
        )

        if not retrieved_docs:
            answer_text = "I could not find any relevant information in the uploaded documents."
            yield _sse_event("token", {"text": answer_text})
            yield _sse_event("verifying", {"status": "verifying"})
            yield _sse_event("verification", {"claims": []})
            yield _sse_event(
                "done",
                {
                    "answer_id": None,
                    "question": question,
                    "answer": answer_text,
                    "sources": [],
                    "claims": [],
                    "retrieved_chunk_count": 0,
                    "conversation_id": payload.conversation_id,
                },
            )
            return

        messages = _build_messages(question=question, context=context)
        collected_parts: list[str] = []

        try:
            if hasattr(llm, "stream"):
                for chunk in llm.stream(messages):
                    piece = _extract_text_content(
                        getattr(chunk, "content", chunk), strip=False
                    )
                    if piece:
                        collected_parts.append(piece)
                        yield _sse_event("token", {"text": piece})
            else:
                response = llm.invoke(messages)
                piece = _extract_text_content(getattr(response, "content", response))
                if piece:
                    collected_parts.append(piece)
                    yield _sse_event("token", {"text": piece})
        except Exception:
            yield _sse_event(
                "error",
                {"error": "LLM service failed to generate an answer. Please try again later."},
            )
            return

        answer_text = "".join(collected_parts).strip()
        if not answer_text:
            answer_text = "I could not find the answer in the provided documents."
            yield _sse_event("token", {"text": answer_text})

        answer_id: str | None = None
        try:
            ans_record = record_answer(
                db,
                question=question,
                answer=answer_text,
                conversation_id=payload.conversation_id,
                user_id=current_user,
                model=settings.llm_config.get("model"),
                version_snapshot=active_versions,
            )
            answer_id = ans_record.id
        except Exception:
            answer_id = None

        yield _sse_event("verifying", {"status": "verifying"})

        claims = verify_claims(
            answer_id=answer_id,
            answer_text=answer_text,
            retrieved_docs=retrieved_docs,
            llm=llm,
            settings=settings,
            db=db,
        )

        yield _sse_event("verification", {"claims": claims})
        yield _sse_event(
            "done",
            {
                "answer_id": answer_id,
                "question": question,
                "answer": answer_text,
                "sources": citation_dicts,
                "claims": claims,
                "retrieved_chunk_count": len(retrieved_docs),
                "conversation_id": payload.conversation_id,
            },
        )

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


def _to_answer_item(row: AnswerRecord) -> AnswerHistoryItem:
    return AnswerHistoryItem(
        id=row.id,
        question=row.question,
        answer=row.answer,
        conversation_id=row.conversation_id,
        user_id=row.user_id,
        model=row.model,
        freshness_status=row.freshness_status,
        staleness_reason=row.staleness_reason,
        superseded_by_answer_id=row.superseded_by_answer_id,
        created_at=row.created_at.isoformat(),
    )


@router.get("/answers", response_model=AnswerListResponse)
async def list_answers(
    conversation_id: str | None = None,
    db: Session = Depends(get_app_db),
    current_user: str | None = Depends(get_current_user),
) -> AnswerListResponse:
    stmt = select(AnswerRecord).order_by(AnswerRecord.created_at.desc())
    if current_user is not None:
        stmt = stmt.where(AnswerRecord.user_id == current_user)
    if conversation_id is not None:
        stmt = stmt.where(AnswerRecord.conversation_id == conversation_id)

    rows = list(db.scalars(stmt).all())
    return AnswerListResponse(
        total_answers=len(rows),
        answers=[_to_answer_item(r) for r in rows],
    )


@router.post(
    "/answers/{answer_id}/regenerate",
    response_model=RegenerateAnswerResponse,
)
async def regenerate_answer(
    answer_id: str,
    settings: Settings = Depends(get_app_settings),
    vector_store: BaseVectorStore = Depends(get_app_vector_store),
    llm: Any = Depends(get_app_llm),
    db: Session = Depends(get_app_db),
    current_user: str | None = Depends(get_current_user),
) -> RegenerateAnswerResponse:
    old_row = db.get(AnswerRecord, answer_id.strip())
    if old_row is None:
        raise HTTPException(status_code=404, detail="Answer not found.")
    if current_user is not None and old_row.user_id != current_user:
        raise HTTPException(
            status_code=403, detail="Not authorized to regenerate this answer."
        )

    allowed_ids = _allowed_doc_ids(db, current_user)
    try:
        search_kwargs: dict[str, Any] = {"top_k": settings.top_k}
        if hasattr(vector_store, "get_version_map"):
            search_kwargs["latest_only"] = True
        retrieved_docs = vector_store.similarity_search(old_row.question, **search_kwargs)
        retrieved_docs = _filter_docs_for_user(retrieved_docs, allowed_ids)
    except RuntimeError as exc:
        raise HTTPException(
            status_code=400,
            detail="No documents are indexed yet.",
        ) from exc

    rag_result = answer_question(
        question=old_row.question,
        settings=settings,
        vector_store=vector_store,
        llm=llm,
        conversation_id=old_row.conversation_id,
        user_id=current_user,
    )

    active_versions = (
        vector_store.get_version_map()
        if hasattr(vector_store, "get_version_map")
        else {}
    )
    new_row = record_answer(
        db,
        question=old_row.question,
        answer=rag_result.answer,
        conversation_id=old_row.conversation_id,
        user_id=current_user,
        model=settings.llm_config.get("model"),
        version_snapshot=active_versions,
    )

    old_row.superseded_by_answer_id = new_row.id
    db.commit()
    db.refresh(old_row)

    claims = verify_claims(
        answer_id=new_row.id,
        answer_text=rag_result.answer,
        retrieved_docs=retrieved_docs,
        llm=llm,
        settings=settings,
        db=db,
    )

    return RegenerateAnswerResponse(
        old_answer=_to_answer_item(old_row),
        new_answer=_to_answer_item(new_row),
        sources=[
            SourceCitationResponse(**c.model_dump()) for c in rag_result.sources
        ],
        claims=[VerifiedClaimResponse(**c) for c in claims],
    )
