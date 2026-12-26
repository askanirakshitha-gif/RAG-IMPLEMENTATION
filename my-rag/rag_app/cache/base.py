from abc import ABC, abstractmethod
from typing import Any


class BaseCache(ABC):
    @abstractmethod
    def get(self, key: str) -> Any | None:
        """Retrieve a cached value or None if missing/expired."""
        raise NotImplementedError

    @abstractmethod
    def set(self, key: str, value: Any, ttl_seconds: int | None = None) -> None:
        """Store a value in the cache with an optional TTL."""
        raise NotImplementedError

    @abstractmethod
    def delete(self, key: str) -> None:
        """Delete a cached value by key."""
        raise NotImplementedError

    @abstractmethod
    def clear(self) -> None:
        """Clear all entries from the cache."""
        raise NotImplementedError

    @staticmethod
    def build_key(
        query: str,
        version_map: dict[str, int] | None = None,
        *,
        user_id: str | None = None,
        top_k: int | None = None,
    ) -> str:
        """Build a deterministic cache key incorporating document versions."""
        import hashlib
        import json

        normalized_versions = sorted(
            (str(doc_id), int(ver)) for doc_id, ver in (version_map or {}).items()
        )
        payload = json.dumps(
            {
                "query": query.strip().lower(),
                "versions": normalized_versions,
                "user_id": user_id,
                "top_k": top_k,
            },
            sort_keys=True,
        )
        return f"rag:{hashlib.sha256(payload.encode('utf-8')).hexdigest()}"
