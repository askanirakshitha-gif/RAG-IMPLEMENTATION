import sys
from pathlib import Path

from langchain_core.documents import Document

MY_RAG_DIR = Path(__file__).resolve().parent.parent
if str(MY_RAG_DIR) not in sys.path:
    sys.path.insert(0, str(MY_RAG_DIR))

from eval.run_eval import compare_retrieval_modes, render_comparison_markdown
from rag_app.core.retrieval import (
    BM25Index,
    reciprocal_rank_fusion,
    retrieve_documents,
)


class FakeStore:
    def __init__(self, docs: list[Document], dense_order: list[Document] | None = None):
        self.docs = docs
        self.dense_order = dense_order if dense_order is not None else docs

    def get_version_map(self) -> dict[str, int]:
        return {}

    def similarity_search(self, query: str, top_k: int = 5, latest_only: bool = True, document_versions=None):
        return self.dense_order[:top_k]


class MockReranker:
    def rerank(self, query: str, documents: list[Document], top_k: int) -> list[Document]:
        # Prioritize document containing 'ERR-502'
        ranked = sorted(
            documents,
            key=lambda d: (1 if "ERR-502" in d.page_content else 0),
            reverse=True,
        )
        return ranked[:top_k]


def test_bm25_and_rrf_boost_exact_match():
    d1 = Document(page_content="General networking lab manual.", metadata={"chunk_id": "c1", "source": "a.pdf", "page": 1, "version_number": 1, "is_latest": True})
    d2 = Document(page_content="Error code ERR-502 occurs on port 8080 timeout.", metadata={"chunk_id": "c2", "source": "a.pdf", "page": 2, "version_number": 1, "is_latest": True})
    d3 = Document(page_content="Database backup retention is 30 days.", metadata={"chunk_id": "c3", "source": "b.pdf", "page": 1, "version_number": 1, "is_latest": True})

    bm25_hits = BM25Index([d1, d2, d3]).search("ERR-502 timeout", top_k=2)
    assert bm25_hits[0].metadata["chunk_id"] == "c2"

    fused = reciprocal_rank_fusion([[d1, d2], [d2, d1]], rrf_k=60)
    assert {d.metadata["chunk_id"] for d in fused} == {"c1", "c2"}


def test_retrieve_documents_respects_latest_only_and_user_id():
    alice_old = Document(
        page_content="Attendance policy is 75%.",
        metadata={"chunk_id": "a_v1", "document_id": "doc-a", "source": "p.pdf", "page": 1, "version_number": 1, "is_latest": False, "user_id": "alice"},
    )
    alice_new = Document(
        page_content="Attendance policy is 80%.",
        metadata={"chunk_id": "a_v2", "document_id": "doc-a", "source": "p.pdf", "page": 1, "version_number": 2, "is_latest": True, "user_id": "alice"},
    )
    bob_doc = Document(
        page_content="Bob private attendance policy is 90%.",
        metadata={"chunk_id": "b_v1", "document_id": "doc-b", "source": "b.pdf", "page": 1, "version_number": 1, "is_latest": True, "user_id": "bob"},
    )
    store = FakeStore([alice_old, alice_new, bob_doc])

    alice_hits = retrieve_documents(
        "attendance policy",
        store,
        top_k=5,
        mode="hybrid",
        latest_only=True,
        user_id="alice",
    )
    assert [d.metadata["chunk_id"] for d in alice_hits] == ["a_v2"]

    bob_hits = retrieve_documents(
        "attendance policy",
        store,
        top_k=5,
        mode="dense",
        latest_only=True,
        user_id="bob",
    )
    assert [d.metadata["chunk_id"] for d in bob_hits] == ["b_v1"]


def test_hybrid_rerank_mode_uses_reranker():
    d1 = Document(page_content="General overview.", metadata={"chunk_id": "c1", "is_latest": True})
    d2 = Document(page_content="Error ERR-502 troubleshooting guide.", metadata={"chunk_id": "c2", "is_latest": True})
    store = FakeStore([d1, d2], dense_order=[d1, d2])

    hits = retrieve_documents(
        "ERR-502",
        store,
        top_k=2,
        mode="hybrid_rerank",
        reranker=MockReranker(),
    )
    assert hits[0].metadata["chunk_id"] == "c2"


def test_eval_compare_retrieval_modes_outputs_table():
    cmp_results = compare_retrieval_modes(top_k=5)
    assert set(cmp_results.keys()) == {"dense", "hybrid", "hybrid_rerank"}
    md = render_comparison_markdown(cmp_results)
    assert "| `dense` |" in md
    assert "| `hybrid` |" in md
    assert "| `hybrid_rerank` |" in md
