from abc import ABC, abstractmethod
from typing import Any

from langchain_core.documents import Document


class BaseVectorStore(ABC):
    @abstractmethod
    def add_documents(self, documents: list[Document]) -> None:
        """Embed and add documents to the vector store."""
        raise NotImplementedError

    @abstractmethod
    def similarity_search(self, query: str, top_k: int | None = None) -> list[Document]:
        """Return the top_k most similar documents for the given query."""
        raise NotImplementedError

    @abstractmethod
    def save(self, path: str | None = None) -> None:
        """Persist the vector store to disk."""
        raise NotImplementedError

    @abstractmethod
    def load(self, path: str | None = None) -> None:
        """Load an existing vector store from disk."""
        raise NotImplementedError

    @classmethod
    @abstractmethod
    def from_config(cls, config: dict[str, Any]) -> "BaseVectorStore":
        """Instantiate a vector store from a configuration dictionary."""
        raise NotImplementedError
