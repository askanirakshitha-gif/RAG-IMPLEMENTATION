import hashlib
import logging
import math
import re
import threading
from collections import Counter
from typing import Any

from langchain_core.documents import Document

from rag_app.config import Settings, get_settings

logger = logging.getLogger(__name__)

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall((text or "").lower())


def _doc_key(doc: Document) -> str:
    meta = getattr(doc, "metadata", None) or {}
    chunk_id = meta.get("chunk_id")
    if chunk_id:
        return str(chunk_id)
    source = str(meta.get("source") or "")
    page = str(meta.get("page") or "")
    digest = hashlib.sha1((doc.page_content or "").encode("utf-8")).hexdigest()[:12]
    return f"{source}:{page}:{digest}"


class BM25Index:
    """Lightweight Okapi BM25 index over LangChain Documents."""

    def __init__(
        self,
        documents: list[Document],
        *,
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        self.documents = documents
        self.k1 = k1
        self.b = b
        self._doc_tokens: list[Counter[str]] = []
        self._doc_lens: list[int] = []
        self._df: Counter[str] = Counter()

        for doc in documents:
            tokens = tokenize(doc.page_content or "")
            counts = Counter(tokens)
            self._doc_tokens.append(counts)
            self._doc_lens.append(len(tokens))
            for term in counts:
                self._df[term] += 1

        self._n = len(documents)
        self._avgdl = (sum(self._doc_lens) / self._n) if self._n > 0 else 0.0

    def search(self, query: str, top_k: int = 10) -> list[Document]:
        if self._n == 0 or top_k <= 0:
            return []

        q_terms = tokenize(query)
        if not q_terms:
            return []

        scores: list[tuple[float, int]] = []
        for idx, counts in enumerate(self._doc_tokens):
            dl = self._doc_lens[idx]
            score = 0.0
            for term in q_terms:
                tf = counts.get(term, 0)
                if tf == 0:
                    continue
                df = self._df.get(term, 0)
                idf = math.log(1.0 + (self._n - df + 0.5) / (df + 0.5))
                denom = tf + self.k1 * (
                    1.0 - self.b + self.b * (dl / self._avgdl if self._avgdl > 0 else 1.0)
                )
                score += idf * ((tf * (self.k1 + 1.0)) / denom)
            if score > 0.0:
                scores.append((score, idx))

        scores.sort(key=lambda item: item[0], reverse=True)
        return [self.documents[idx] for _, idx in scores[:top_k]]


def reciprocal_rank_fusion(
    ranked_lists: list[list[Document]],
    *,
    rrf_k: int = 60,
    top_k: int | None = None,
) -> list[Document]:
    """Merge multiple ranked document lists using Reciprocal Rank Fusion."""
    scores: dict[str, float] = {}
    docs_by_key: dict[str, Document] = {}

    for docs in ranked_lists:
        seen_in_list: set[str] = set()
        for rank, doc in enumerate(docs, start=1):
            key = _doc_key(doc)
            if key in seen_in_list:
                continue
            seen_in_list.add(key)
            docs_by_key.setdefault(key, doc)
            scores[key] = scores.get(key, 0.0) + (1.0 / (rrf_k + rank))

    ordered_keys = sorted(scores.keys(), key=lambda k: scores[k], reverse=True)
    fused = [docs_by_key[k] for k in ordered_keys]
    return fused[:top_k] if top_k is not None else fused


class CrossEncoderReranker:
    """Optional lazy-loading cross-encoder reranker."""

    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2") -> None:
        self.model_name = model_name
        self._lock = threading.RLock()
        self._model = None

    def _ensure_loaded(self) -> None:
        with self._lock:
            if self._model is None:
                from sentence_transformers import CrossEncoder

                self._model = CrossEncoder(self.model_name)

    def rerank(self, query: str, documents: list[Document], top_k: int) -> list[Document]:
        if not documents:
            return []
        self._ensure_loaded()
        assert self._model is not None
        pairs = [(query, doc.page_content or "") for doc in documents]
        scores = self._model.predict(pairs)
        ranked = sorted(
            zip(scores, documents),
            key=lambda item: float(item[0]),
            reverse=True,
        )
        return [doc for _, doc in ranked[:top_k]]


_reranker_instance: CrossEncoderReranker | None = None


def get_reranker(model_name: str | None = None) -> CrossEncoderReranker:
    global _reranker_instance
    resolved = model_name or get_settings().reranker_model
    if _reranker_instance is None or _reranker_instance.model_name != resolved:
        _reranker_instance = CrossEncoderReranker(model_name=resolved)
    return _reranker_instance


def _filter_candidates(
    docs: list[Document],
    *,
    latest_only: bool = True,
    document_versions: dict[str, int] | None = None,
    user_id: str | None = None,
) -> list[Document]:
    filtered: list[Document] = []
    for doc in docs:
        meta = getattr(doc, "metadata", None) or {}
        doc_id = str(meta.get("document_id") or "")
        version = int(meta.get("version_number", 1))
        is_latest = bool(meta.get("is_latest", True))
        doc_owner = meta.get("user_id")

        if user_id is not None and doc_owner != user_id:
            continue

        if document_versions is not None and doc_id in document_versions:
            if version != document_versions[doc_id]:
                continue
        elif latest_only and not is_latest:
            continue

        filtered.append(doc)
    return filtered


def _extract_corpus_from_store(vector_store: Any) -> list[Document]:
    """Read raw documents from FAISSVectorStore or an in-memory fake store."""
    inner = getattr(vector_store, "store", None)
    if inner is not None:
        docstore_dict = getattr(getattr(inner, "docstore", None), "_dict", None)
        if isinstance(docstore_dict, dict):
            return list(docstore_dict.values())
    docs_attr = getattr(vector_store, "docs", None)
    if isinstance(docs_attr, list):
        return list(docs_attr)
    return []


def retrieve_documents(
    query: str,
    vector_store: Any,
    *,
    top_k: int | None = None,
    mode: str | None = None,
    latest_only: bool = True,
    document_versions: dict[str, int] | None = None,
    user_id: str | None = None,
    reranker: Any | None = None,
    settings: Settings | None = None,
) -> list[Document]:
    """Retrieve documents using dense, hybrid (BM25+FAISS RRF), or hybrid+rerank."""
    active_settings = settings or get_settings()
    resolved_k = active_settings.top_k if top_k is None else top_k
    resolved_mode = (mode or active_settings.retrieval_mode or "hybrid").strip().lower()
    candidate_k = max(resolved_k, active_settings.retrieval_candidate_k)

    if resolved_k <= 0:
        raise ValueError("top_k must be greater than zero.")

    # Dense retrieval (with latest-version support when store supports it).
    search_kwargs: dict[str, Any] = {"top_k": candidate_k}
    if hasattr(vector_store, "get_version_map"):
        search_kwargs["latest_only"] = latest_only
        if document_versions is not None:
            search_kwargs["document_versions"] = document_versions
    dense_raw = vector_store.similarity_search(query, **search_kwargs)
    dense_hits = _filter_candidates(
        dense_raw,
        latest_only=latest_only,
        document_versions=document_versions,
        user_id=user_id,
    )

    if resolved_mode == "dense":
        return dense_hits[:resolved_k]

    # BM25 lexical retrieval over the same filtered corpus.
    corpus = _filter_candidates(
        _extract_corpus_from_store(vector_store),
        latest_only=latest_only,
        document_versions=document_versions,
        user_id=user_id,
    )
    bm25_hits = BM25Index(corpus).search(query, top_k=candidate_k) if corpus else []

    fused = reciprocal_rank_fusion(
        [dense_hits, bm25_hits],
        rrf_k=active_settings.rrf_k,
        top_k=candidate_k,
    )

    use_rerank = resolved_mode in {"hybrid_rerank", "hybrid+rerank"} or (
        resolved_mode == "hybrid" and active_settings.reranker_enabled
    )
    if use_rerank and fused:
        active_reranker = reranker or get_reranker(active_settings.reranker_model)
        try:
            return active_reranker.rerank(query, fused, top_k=resolved_k)
        except Exception as exc:
            logger.warning("Reranker failed (%s); falling back to RRF order.", exc)

    return fused[:resolved_k]
