from pathlib import Path

from fastapi import APIRouter, Depends

from rag_app.api.deps import get_app_settings
from rag_app.api.schemas import HealthResponse
from rag_app.config import Settings
from rag_app.vectorstores import registry as vs_registry

router = APIRouter(prefix="/api", tags=["health"])


@router.get("/health", response_model=HealthResponse)
async def health_check(settings: Settings = Depends(get_app_settings)) -> HealthResponse:
    """Return API, LLM config, and vector store status without calling Gemini."""
    llm_configured = bool(str(settings.llm_config.get("api_key") or "").strip())
    index_file = Path(settings.index_dir) / "index.faiss"
    index_ready = index_file.exists()

    indexed_documents = 0
    store = vs_registry._vector_store_instance
    if store is not None and hasattr(store, "list_documents"):
        indexed_documents = len(store.list_documents())

    return HealthResponse(
        status="ok",
        api_status="healthy",
        llm_provider=settings.llm_provider,
        llm_model=settings.llm_config.get("model"),
        llm_configured=llm_configured,
        vector_store=settings.vector_store,
        embedding_model=settings.embedding_model,
        index_dir=settings.index_dir,
        index_ready=index_ready,
        indexed_documents=indexed_documents,
    )
