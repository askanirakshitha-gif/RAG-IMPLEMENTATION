import os
import threading
from pathlib import Path
from typing import Any

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings

from rag_app.vectorstores.base import BaseVectorStore


class FAISSVectorStore(BaseVectorStore):
    def __init__(
        self,
        embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2",
        index_dir: str = "faiss_index",
        top_k: int = 5,
    ) -> None:
        self.embedding_model = embedding_model
        self.index_dir = index_dir
        self.top_k = top_k
        self._lock = threading.RLock()
        self.embeddings = HuggingFaceEmbeddings(model_name=self.embedding_model)
        self.store: FAISS | None = None

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "FAISSVectorStore":
        return cls(
            embedding_model=config.get(
                "embedding_model", "sentence-transformers/all-MiniLM-L6-v2"
            ),
            index_dir=config.get("index_dir", "faiss_index"),
            top_k=config.get("top_k", 5),
        )

    def add_documents(self, documents: list[Document]) -> None:
        if not documents:
            return

        with self._lock:
            if self.store is None:
                self.store = FAISS.from_documents(documents, self.embeddings)
            else:
                self.store.add_documents(documents)

    def add_texts(
        self,
        texts: list[str],
        metadatas: list[dict[str, Any]] | None = None,
    ) -> None:
        if not texts:
            return

        if metadatas is not None and len(metadatas) != len(texts):
            raise ValueError("Length of metadatas must match length of texts.")

        documents = [
            Document(
                page_content=text,
                metadata=metadatas[i] if metadatas is not None else {},
            )
            for i, text in enumerate(texts)
        ]
        self.add_documents(documents)

    def similarity_search(
        self, query: str, top_k: int | None = None
    ) -> list[Document]:
        with self._lock:
            if self.store is None:
                raise RuntimeError(
                    "FAISS vector store is empty. Add documents or load an existing index first."
                )

            k = self.top_k if top_k is None else top_k
            if k <= 0:
                raise ValueError("top_k must be greater than zero.")

            return self.store.similarity_search(query, k=k)

    def save(self, path: str | None = None) -> None:
        with self._lock:
            if self.store is None:
                raise RuntimeError("Cannot save an empty FAISS vector store.")

            target_dir = path or self.index_dir
            os.makedirs(target_dir, exist_ok=True)
            self.store.save_local(target_dir)

    def load(self, path: str | None = None) -> None:
        target_dir = path or self.index_dir
        index_file = Path(target_dir) / "index.faiss"
        if not index_file.exists():
            raise FileNotFoundError(
                f"FAISS index not found at: {index_file}"
            )

        with self._lock:
            self.store = FAISS.load_local(
                target_dir,
                self.embeddings,
                allow_dangerous_deserialization=True,
            )

    def list_documents(self) -> list[dict[str, Any]]:
        """Return unique indexed documents and chunk counts from the FAISS docstore."""
        with self._lock:
            if self.store is None:
                return []

            docstore_dict = getattr(self.store.docstore, "_dict", {})
            grouped: dict[str, dict[str, Any]] = {}

            for doc in docstore_dict.values():
                meta = dict(getattr(doc, "metadata", {}) or {})
                doc_id = str(meta.get("document_id") or "unknown")
                if doc_id not in grouped:
                    grouped[doc_id] = {
                        "document_id": doc_id,
                        "source": str(meta.get("source") or "unknown"),
                        "total_pages": meta.get("total_pages"),
                        "chunk_count": 0,
                    }
                grouped[doc_id]["chunk_count"] += 1

            return sorted(grouped.values(), key=lambda item: (item["source"], item["document_id"]))

    def delete_document(self, document_id: str, path: str | None = None) -> int:
        """Delete a document and its chunks safely by rebuilding the FAISS index.

        Returns the number of removed chunks.
        """
        with self._lock:
            if self.store is None:
                return 0

            docstore_dict = getattr(self.store.docstore, "_dict", {})
            remaining_docs: list[Document] = []
            deleted_count = 0

            for doc in docstore_dict.values():
                meta = dict(getattr(doc, "metadata", {}) or {})
                if str(meta.get("document_id") or "") == document_id:
                    deleted_count += 1
                else:
                    remaining_docs.append(doc)

            if deleted_count == 0:
                return 0

            target_dir = path or self.index_dir
            if remaining_docs:
                self.store = FAISS.from_documents(remaining_docs, self.embeddings)
                os.makedirs(target_dir, exist_ok=True)
                self.store.save_local(target_dir)
            else:
                self.store = None
                for fname in ("index.faiss", "index.pkl"):
                    fpath = Path(target_dir) / fname
                    if fpath.exists():
                        fpath.unlink()

            return deleted_count
