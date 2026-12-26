import io
import logging
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from langchain_core.documents import Document
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject
from sqlalchemy import inspect

MY_RAG_DIR = Path(__file__).resolve().parent.parent
if str(MY_RAG_DIR) not in sys.path:
    sys.path.insert(0, str(MY_RAG_DIR))

from rag_app.api.deps import get_app_cache, get_app_db, get_app_llm, get_app_vector_store
from rag_app.api.main import create_app
from rag_app.cache.base import BaseCache
from rag_app.cache.memory_cache import InMemoryCache
from rag_app.core.chunking import chunk_documents
from rag_app.core.generation import answer_question
from rag_app.core.ingestion import ingest_and_chunk_pdf
from rag_app.db.models import AnswerRecord, ClaimEvidenceRecord, ClaimRecord
from rag_app.db.session import get_engine, get_session_factory, init_db
from rag_app.vectorstores.faiss_store import FAISSVectorStore
from scripts.reindex import reindex_existing_store


def make_pdf(pages: list[tuple[str | None, str | None]]) -> bytes:
    """Create a real in-memory PDF with optional heading (larger font) + body text."""
    writer = PdfWriter()
    for heading, body in pages:
        page = writer.add_blank_page(width=612, height=792)
        if heading is None and body is None:
            continue

        font = DictionaryObject(
            {
                NameObject("/Type"): NameObject("/Font"),
                NameObject("/Subtype"): NameObject("/Type1"),
                NameObject("/BaseFont"): NameObject("/Helvetica"),
            }
        )
        font_ref = writer._add_object(font)
        page[NameObject("/Resources")] = DictionaryObject(
            {NameObject("/Font"): DictionaryObject({NameObject("/F1"): font_ref})}
        )

        cmds: list[str] = []
        if heading:
            esc_h = heading.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
            cmds.append(f"BT /F1 18 Tf 72 740 Td ({esc_h}) Tj ET")
        if body:
            esc_b = body.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
            cmds.append(f"BT /F1 11 Tf 72 700 Td ({esc_b}) Tj ET")

        stream = DecodedStreamObject()
        stream.set_data("\n".join(cmds).encode("latin-1"))
        page[NameObject("/Contents")] = writer._add_object(stream)

    buf = io.BytesIO()
    writer.write(buf)
    return buf.getvalue()


class FakeVectorStore:
    def __init__(self):
        self._lock = threading.RLock()
        self.docs: list[Document] = []
        self.saved = False

    def add_documents(self, documents: list[Document]) -> None:
        with self._lock:
            self.docs.extend(documents)

    def similarity_search(
        self,
        query: str,
        top_k: int | None = None,
        *,
        latest_only: bool = True,
        document_versions: dict[str, int] | None = None,
    ) -> list[Document]:
        k = top_k or len(self.docs) or 5
        results = []
        for doc in self.docs:
            meta = doc.metadata or {}
            doc_id = str(meta.get("document_id") or "")
            ver = int(meta.get("version_number", 1))
            is_latest = bool(meta.get("is_latest", True))
            if document_versions is not None and doc_id in document_versions:
                if ver != document_versions[doc_id]:
                    continue
            elif latest_only and not is_latest:
                continue
            results.append(doc)
        return results[:k]

    def mark_document_not_latest(self, document_id: str) -> int:
        updated = 0
        for doc in self.docs:
            if doc.metadata.get("document_id") == document_id and doc.metadata.get("is_latest", True):
                doc.metadata["is_latest"] = False
                updated += 1
        return updated

    def get_version_map(self) -> dict[str, int]:
        versions: dict[str, int] = {}
        for doc in self.docs:
            doc_id = str(doc.metadata.get("document_id") or "")
            if not doc_id:
                continue
            ver = int(doc.metadata.get("version_number", 1))
            if doc_id not in versions or ver > versions[doc_id]:
                versions[doc_id] = ver
        return versions

    def list_documents(self) -> list[dict]:
        grouped: dict[str, dict] = {}
        for doc in self.docs:
            meta = doc.metadata or {}
            doc_id = str(meta.get("document_id") or "unknown")
            if doc_id not in grouped:
                grouped[doc_id] = {
                    "document_id": doc_id,
                    "source": str(meta.get("source") or "unknown"),
                    "total_pages": meta.get("total_pages"),
                    "chunk_count": 0,
                }
            grouped[doc_id]["chunk_count"] += 1
        return list(grouped.values())

    def delete_document(self, document_id: str) -> int:
        before = len(self.docs)
        self.docs = [d for d in self.docs if d.metadata.get("document_id") != document_id]
        return before - len(self.docs)

    def save(self, path: str | None = None) -> None:
        self.saved = True

    def load(self, path: str | None = None) -> None:
        pass


class MockGemini:
    def __init__(self, reply: str = "Grounded answer."):
        self.reply = reply
        self.calls = 0

    def invoke(self, messages):
        self.calls += 1
        return SimpleNamespace(content=self.reply)


def test_sqlite_schema_has_all_required_tables(tmp_path: Path):
    db_url = f"sqlite:///{tmp_path / 'schema.db'}"
    init_db(db_url)
    tables = set(inspect(get_engine(db_url)).get_table_names())
    assert {
        "documents",
        "document_versions",
        "chunks",
        "answers",
        "claims",
        "claim_evidence",
    }.issubset(tables)


def test_pdfplumber_extracts_page_bboxes_and_heading():
    pdf = make_pdf([("Architecture Overview", "FAISS stores vector embeddings for fast retrieval.")])
    res, chunks = ingest_and_chunk_pdf(pdf, "design.pdf")
    assert res.status == "success"
    assert len(chunks) == 1
    meta = chunks[0].metadata
    assert meta["page"] == 1
    assert meta["section_heading"] == "Architecture Overview"
    assert isinstance(meta["bboxes"], list)
    assert len(meta["bboxes"]) > 0
    first_box = meta["bboxes"][0]
    assert {"x0", "top", "x1", "bottom", "text"}.issubset(first_box.keys())


def test_token_limit_warning_logged(caplog):
    long_text = " ".join(["embedding"] * 300)
    doc = Document(
        page_content=long_text,
        metadata={"document_id": "d1", "source": "long.pdf", "page": 1},
    )
    with caplog.at_level(logging.WARNING, logger="rag_app.core.chunking"):
        chunks = chunk_documents([doc], chunk_size=2000, chunk_overlap=100, max_tokens=50)
    assert len(chunks) >= 1
    assert chunks[0].metadata["exceeds_token_limit"] is True
    assert any("exceeding embedding model token limit" in r.message for r in caplog.records)


def test_cache_key_includes_document_version():
    k1 = BaseCache.build_key("What is the budget?", {"doc-1": 1}, user_id="u1", top_k=5)
    k2 = BaseCache.build_key("What is the budget?", {"doc-1": 2}, user_id="u1", top_k=5)
    k1_repeat = BaseCache.build_key("what is the budget?", {"doc-1": 1}, user_id="u1", top_k=5)
    assert k1 == k1_repeat
    assert k1 != k2


def test_upload_new_version_preserves_old_and_retrieves_latest_only(tmp_path: Path):
    db_url = f"sqlite:///{tmp_path / 'versions.db'}"
    init_db(db_url)
    session_factory = get_session_factory(db_url)

    store = FakeVectorStore()
    llm = MockGemini("Budget is 500 crore INR.")
    cache = InMemoryCache()

    def override_db():
        s = session_factory()
        try:
            yield s
        finally:
            s.close()

    app = create_app()
    app.dependency_overrides[get_app_vector_store] = lambda: store
    app.dependency_overrides[get_app_llm] = lambda: llm
    app.dependency_overrides[get_app_db] = override_db
    app.dependency_overrides[get_app_cache] = lambda: cache
    client = TestClient(app)

    # Upload v1
    pdf_v1 = make_pdf([("Budget Section", "The budget is 400 crore INR.")])
    r1 = client.post("/api/upload", files=[("files", ("policy.pdf", pdf_v1, "application/pdf"))])
    assert r1.status_code == 200, r1.text
    doc_id = r1.json()["files"][0]["document_id"]
    assert r1.json()["files"][0]["version_number"] == 1

    # Query v1 (populates cache & records answer)
    q1 = client.post("/api/query", json={"question": "What is the budget?", "user_id": "u1"})
    assert q1.status_code == 200
    assert llm.calls == 1
    assert q1.json()["sources"][0]["version_number"] == 1

    # Repeat query hits cache
    q1_cached = client.post("/api/query", json={"question": "What is the budget?", "user_id": "u1"})
    assert q1_cached.status_code == 200
    assert llm.calls == 1

    # Upload v2 for same document_id without deleting v1
    pdf_v2 = make_pdf([("Budget Section", "The budget is 500 crore INR.")])
    r2 = client.post(
        "/api/upload",
        data={"document_id": doc_id},
        files=[("files", ("policy_v2.pdf", pdf_v2, "application/pdf"))],
    )
    assert r2.status_code == 200, r2.text
    assert r2.json()["files"][0]["version_number"] == 2

    # Both versions exist in DB history
    rv = client.get(f"/api/documents/{doc_id}/versions")
    assert rv.status_code == 200
    assert rv.json()["total_versions"] == 2
    assert [v["version_number"] for v in rv.json()["versions"]] == [1, 2]

    # Default retrieval returns ONLY latest version (v2), and cache busted
    q2 = client.post("/api/query", json={"question": "What is the budget?", "user_id": "u1"})
    assert q2.status_code == 200
    assert llm.calls == 2
    assert all(s["version_number"] == 2 for s in q2.json()["sources"])

    # Older version still preserved in store when latest_only=False
    all_hits = store.similarity_search("budget", top_k=10, latest_only=False)
    assert {d.metadata["version_number"] for d in all_hits} == {1, 2}

    # Explicit version lookup still works
    v1_hits = store.similarity_search("budget", top_k=10, document_versions={doc_id: 1})
    assert {d.metadata["version_number"] for d in v1_hits} == {1}

    # Verify answers table persisted rows and claims/claim_evidence tables accept inserts
    with session_factory() as db:
        answers = db.query(AnswerRecord).all()
        assert len(answers) >= 2
        claim = ClaimRecord(id="c1", answer_id=answers[0].id, claim_text="Budget is 400 crore INR.")
        db.add(claim)
        db.flush()
        db.add(
            ClaimEvidenceRecord(
                id="e1",
                claim_id=claim.id,
                document_id=doc_id,
                version_number=1,
                page_number=1,
            )
        )
        db.commit()


def test_reindex_script_backfills_legacy_documents(tmp_path: Path):
    db_url = f"sqlite:///{tmp_path / 'reindex.db'}"

    legacy_doc = Document(
        page_content="Legacy document content from before versioning.",
        metadata={"document_id": "legacy-1", "source": "legacy.pdf", "page": 1, "total_pages": 1},
    )

    fake_inner_store = SimpleNamespace(docstore=SimpleNamespace(_dict={"0": legacy_doc}))
    fake_vs = SimpleNamespace(store=fake_inner_store, save=lambda path=None: None)

    summary = reindex_existing_store(
        index_dir=str(tmp_path),
        database_url=db_url,
        vector_store=fake_vs,
    )
    assert summary == {"documents": 1, "versions": 1, "chunks": 1}
    assert legacy_doc.metadata["version_number"] == 1
    assert legacy_doc.metadata["is_latest"] is True

    # Running re-index a second time is idempotent
    summary2 = reindex_existing_store(
        index_dir=str(tmp_path),
        database_url=db_url,
        vector_store=fake_vs,
    )
    assert summary2 == {"documents": 0, "versions": 0, "chunks": 0}
