import os
import threading
from pathlib import Path
from typing import Any

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document

from rag_app.vectorstores.base import BaseVectorStore


def _build_embeddings(
    *,
    embedding_provider: str = "huggingface",
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2",
    google_embedding_model: str = "models/gemini-embedding-001",
    api_key: str | None = None,
):
    provider = (embedding_provider or "huggingface").strip().lower()
    if provider == "auto":
        is_render = os.environ.get("RENDER", "").lower() == "true"
        provider = "google_genai" if (is_render and api_key) else "huggingface"

    if provider == "google_genai":
        from langchain_google_genai import GoogleGenerativeAIEmbeddings

        return GoogleGenerativeAIEmbeddings(
            model=google_embedding_model,
            google_api_key=api_key,
        )

    from langchain_huggingface import HuggingFaceEmbeddings

    return HuggingFaceEmbeddings(model_name=embedding_model)


class FAISSVectorStore(BaseVectorStore):
    def __init__(
        self,
        embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2",
        index_dir: str = "faiss_index",
        top_k: int = 5,
        *,
        embedding_provider: str = "huggingface",
        google_embedding_model: str = "models/gemini-embedding-001",
        api_key: str | None = None,
    ) -> None:
        self.embedding_model = embedding_model
        self.embedding_provider = embedding_provider
        self.google_embedding_model = google_embedding_model
        self.index_dir = index_dir
        self.top_k = top_k
        self._lock = threading.RLock()
        self.embeddings = _build_embeddings(
            embedding_provider=embedding_provider,
            embedding_model=embedding_model,
            google_embedding_model=google_embedding_model,
            api_key=api_key,
        )
        self.store: FAISS | None = None

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "FAISSVectorStore":
        return cls(
            embedding_model=config.get(
                "embedding_model", "sentence-transformers/all-MiniLM-L6-v2"
            ),
            index_dir=config.get("index_dir", "faiss_index"),
            top_k=config.get("top_k", 5),
            embedding_provider=config.get("embedding_provider", "huggingface"),
            google_embedding_model=config.get(
                "google_embedding_model", "models/gemini-embedding-001"
            ),
            api_key=config.get("api_key"),
        )

    def add_documents(self, documents: list[Document], batch_size: int = 10) -> None:
        if not documents:
            return

        import time

        with self._lock:
            for start in range(0, len(documents), batch_size):
                batch = documents[start : start + batch_size]
                last_err: Exception | None = None
                for attempt in range(4):
                    try:
                        if self.store is None:
                            self.store = FAISS.from_documents(batch, self.embeddings)
                        else:
                            self.store.add_documents(batch)
                        last_err = None
                        break
                    except Exception as exc:
                        last_err = exc
                        err_text = str(exc).lower()
                        is_retryable = any(
                            tok in err_text
                            for tok in ("429", "rate", "quota", "resource_exhausted", "timeout", "503")
                        )
                        if not is_retryable or attempt == 3:
                            raise
                        time.sleep(2 ** (attempt + 1))
                if last_err is not None:
                    raise last_err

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
        self,
        query: str,
        top_k: int | None = None,
        *,
        latest_only: bool = True,
        document_versions: dict[str, int] | None = None,
    ) -> list[Document]:
        with self._lock:
            if self.store is None:
                raise RuntimeError(
                    "FAISS vector store is empty. Add documents or load an existing index first."
                )

            k = self.top_k if top_k is None else top_k
            if k <= 0:
                raise ValueError("top_k must be greater than zero.")

            if not latest_only and not document_versions:
                return self.store.similarity_search(query, k=k)

            # Over-fetch candidates so filtering out older versions still returns up to k hits.
            docstore_size = len(getattr(self.store.docstore, "_dict", {})) or k
            candidate_k = max(k, min(docstore_size, k * 4))
            candidates = self.store.similarity_search(query, k=candidate_k)

            filtered: list[Document] = []
            for doc in candidates:
                meta = dict(getattr(doc, "metadata", {}) or {})
                doc_id = str(meta.get("document_id") or "")
                version = int(meta.get("version_number", 1))
                is_latest = bool(meta.get("is_latest", True))

                if document_versions is not None and doc_id in document_versions:
                    if version != document_versions[doc_id]:
                        continue
                elif latest_only and not is_latest:
                    continue

                filtered.append(doc)
                if len(filtered) >= k:
                    break

            return filtered

    def mark_document_not_latest(self, document_id: str) -> int:
        """Mark all existing chunks of a document as non-latest while preserving them."""
        with self._lock:
            if self.store is None:
                return 0

            updated = 0
            docstore_dict = getattr(self.store.docstore, "_dict", {})
            for doc in docstore_dict.values():
                meta = getattr(doc, "metadata", None)
                if isinstance(meta, dict) and str(meta.get("document_id") or "") == document_id:
                    if meta.get("is_latest", True):
                        meta["is_latest"] = False
                        updated += 1
            return updated

    def get_version_map(self) -> dict[str, int]:
        """Return the highest indexed version number per document_id."""
        with self._lock:
            if self.store is None:
                return {}

            versions: dict[str, int] = {}
            docstore_dict = getattr(self.store.docstore, "_dict", {})
            for doc in docstore_dict.values():
                meta = dict(getattr(doc, "metadata", {}) or {})
                doc_id = str(meta.get("document_id") or "")
                if not doc_id:
                    continue
                ver = int(meta.get("version_number", 1))
                if doc_id not in versions or ver > versions[doc_id]:
                    versions[doc_id] = ver
            return versions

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
