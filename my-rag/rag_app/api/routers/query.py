from typing import Any

from fastapi import APIRouter, Depends, HTTPException

from rag_app.api.deps import get_app_llm, get_app_settings, get_app_vector_store
from rag_app.api.schemas import QueryRequest, QueryResponse, SourceCitationResponse
from rag_app.config import Settings
from rag_app.core.generation import RAGError, answer_question
from rag_app.vectorstores.base import BaseVectorStore

router = APIRouter(prefix="/api", tags=["query"])


@router.post("/query", response_model=QueryResponse)
async def query_documents(
    payload: QueryRequest,
    settings: Settings = Depends(get_app_settings),
    vector_store: BaseVectorStore = Depends(get_app_vector_store),
    llm: Any = Depends(get_app_llm),
) -> QueryResponse:
    try:
        rag_result = answer_question(
            question=payload.question,
            top_k=payload.top_k,
            settings=settings,
            vector_store=vector_store,
            llm=llm,
            conversation_id=payload.conversation_id,
            user_id=payload.user_id,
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

    return QueryResponse(
        question=rag_result.question,
        answer=rag_result.answer,
        sources=[
            SourceCitationResponse(**citation.model_dump())
            for citation in rag_result.sources
        ],
        retrieved_chunk_count=rag_result.retrieved_chunk_count,
        conversation_id=payload.conversation_id,
        metadata=rag_result.metadata,
    )
