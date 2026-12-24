import threading
from typing import Any

from fastapi import Depends

from rag_app.config import Settings, get_settings
from rag_app.llms.registry import get_llm
from rag_app.vectorstores.base import BaseVectorStore
from rag_app.vectorstores.registry import get_vector_store

faiss_write_lock = threading.RLock()


def get_app_settings() -> Settings:
    return get_settings()


def get_app_vector_store(
    settings: Settings = Depends(get_app_settings),
) -> BaseVectorStore:
    return get_vector_store(settings)


def get_app_llm(
    settings: Settings = Depends(get_app_settings),
) -> Any:
    return get_llm(settings)
