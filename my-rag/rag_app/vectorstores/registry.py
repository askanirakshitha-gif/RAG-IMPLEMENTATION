from rag_app.config import Settings, get_settings
from rag_app.vectorstores.base import BaseVectorStore
from rag_app.vectorstores.faiss_store import FAISSVectorStore

_vector_store_instance: BaseVectorStore | None = None

VECTOR_STORE_REGISTRY: dict[str, type[BaseVectorStore]] = {
    "faiss": FAISSVectorStore,
}


def get_vector_store(settings: Settings | None = None) -> BaseVectorStore:
    global _vector_store_instance

    if _vector_store_instance is None:
        if settings is None:
            settings = get_settings()

        store_name = settings.vector_store.lower()
        store_cls = VECTOR_STORE_REGISTRY.get(store_name)

        if store_cls is None:
            raise ValueError(
                f"Unsupported vector store: {settings.vector_store}"
            )

        _vector_store_instance = store_cls.from_config(
            {
                "embedding_model": settings.embedding_model,
                "embedding_provider": settings.embedding_provider,
                "google_embedding_model": settings.google_embedding_model,
                "api_key": settings.llm_config.get("api_key"),
                "index_dir": settings.index_dir,
                "top_k": settings.top_k,
            }
        )

    return _vector_store_instance
