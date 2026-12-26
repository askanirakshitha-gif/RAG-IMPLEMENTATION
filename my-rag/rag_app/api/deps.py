import threading
from collections.abc import Generator
from typing import Any

from fastapi import Depends, HTTPException, Request
from sqlalchemy.orm import Session

from rag_app.cache.base import BaseCache
from rag_app.cache.memory_cache import get_cache
from rag_app.config import Settings, get_settings
from rag_app.db.session import get_db
from rag_app.llms.registry import get_llm
from rag_app.services.auth import AuthError, decode_access_token, extract_bearer_token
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


def get_app_db() -> Generator[Session, None, None]:
    yield from get_db()


def get_app_cache() -> BaseCache:
    return get_cache()


def get_current_user(
    request: Request,
    settings: Settings = Depends(get_app_settings),
) -> str | None:
    """Extract the authenticated user_id strictly from the JWT Bearer token.

    - If an ``Authorization`` header is supplied, it MUST be a valid HS256 JWT.
    - If missing and ``settings.auth_enabled`` is True, returns 401 Unauthorized.
    - If missing and ``settings.auth_enabled`` is False, returns None (single-user local mode).
    """
    auth_header = request.headers.get("Authorization")
    try:
        token = extract_bearer_token(auth_header)
        if token is not None:
            payload = decode_access_token(token, settings=settings)
            return str(payload["sub"])
    except AuthError as exc:
        raise HTTPException(status_code=401, detail=str(exc)) from exc

    if settings.auth_enabled:
        raise HTTPException(
            status_code=401,
            detail="Authentication required. Provide a valid Bearer JWT token.",
        )
    return None
