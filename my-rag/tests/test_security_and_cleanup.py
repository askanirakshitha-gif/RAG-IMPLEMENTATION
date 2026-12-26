import base64
import io
import json
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from langchain_core.documents import Document
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

MY_RAG_DIR = Path(__file__).resolve().parent.parent
if str(MY_RAG_DIR) not in sys.path:
    sys.path.insert(0, str(MY_RAG_DIR))

from rag_app.api.deps import (
    get_app_cache,
    get_app_db,
    get_app_llm,
    get_app_settings,
    get_app_vector_store,
)
from rag_app.api.main import create_app
from rag_app.cache.memory_cache import InMemoryCache
from rag_app.config import Settings
from rag_app.db.models import (
    AnswerRecord,
    ChunkRecord,
    DocumentConflictRecord,
    DocumentRecord,
    DocumentVersionRecord,
    VersionComparisonRecord,
)
from rag_app.db.session import get_session_factory, init_db
from rag_app.services.auth import AuthError, create_access_token, decode_access_token


def make_pdf(text: str) -> bytes:
    writer = PdfWriter()
    page = writer.add_blank_page(width=612, height=792)
    font = DictionaryObject(
        {
            NameObject("/Type"): NameObject("/Font"),
            NameObject("/Subtype"): NameObject("/Type1"),
            NameObject("/BaseFont"): NameObject("/Helvetica"),
        }
    )
    page[NameObject("/Resources")] = DictionaryObject(
        {NameObject("/Font"): DictionaryObject({NameObject("/F1"): writer._add_object(font)})}
    )
    escaped = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
    stream = DecodedStreamObject()
    stream.set_data(f"BT /F1 12 Tf 72 720 Td ({escaped}) Tj ET".encode("latin-1"))
    page[NameObject("/Contents")] = writer._add_object(stream)
    buf = io.BytesIO()
    writer.write(buf)
    return buf.getvalue()


class InMemoryStore:
    def __init__(self):
        self._lock = threading.RLock()
        self.docs: list[Document] = []

    def add_documents(self, documents: list[Document]) -> None:
        with self._lock:
            self.docs.extend(documents)

    def similarity_search(self, query: str, top_k: int | None = None, *, latest_only: bool = True, document_versions=None):
        hits = [d for d in self.docs if (not latest_only or d.metadata.get("is_latest", True))]
        return hits[: (top_k or len(hits) or 5)]

    def mark_document_not_latest(self, document_id: str) -> int:
        cnt = 0
        for d in self.docs:
            if d.metadata.get("document_id") == document_id and d.metadata.get("is_latest", True):
                d.metadata["is_latest"] = False
                cnt += 1
        return cnt

    def get_version_map(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for d in self.docs:
            did = str(d.metadata.get("document_id") or "")
            ver = int(d.metadata.get("version_number", 1))
            if did and (did not in out or ver > out[did]):
                out[did] = ver
        return out

    def list_documents(self) -> list[dict]:
        grouped: dict[str, dict] = {}
        for d in self.docs:
            m = d.metadata
            did = str(m.get("document_id") or "unknown")
            if did not in grouped:
                grouped[did] = {
                    "document_id": did,
                    "source": str(m.get("source") or "unknown"),
                    "total_pages": m.get("total_pages"),
                    "chunk_count": 0,
                }
            grouped[did]["chunk_count"] += 1
        return list(grouped.values())

    def delete_document(self, document_id: str) -> int:
        before = len(self.docs)
        self.docs = [d for d in self.docs if d.metadata.get("document_id") != document_id]
        return before - len(self.docs)

    def save(self, path: str | None = None) -> None:
        pass


class MockLLM:
    def stream(self, messages):
        yield SimpleNamespace(content="Alice secret budget is 900 INR.")

    def invoke(self, messages):
        if "atomic factual claims" in str(messages[0].content).lower():
            return SimpleNamespace(content='{"claims": ["Alice secret budget is 900 INR."]}')
        return SimpleNamespace(content="Alice secret budget is 900 INR.")


class MockNLI:
    def score_pairs(self, pairs):
        return [{"entailment": 0.94, "contradiction": 0.02, "neutral": 0.04} for _ in pairs]

    def score_pair(self, premise: str, hypothesis: str):
        return {"entailment": 0.94, "contradiction": 0.02, "neutral": 0.04}


def test_jwt_validation_rejects_expired_tampered_and_alg_none():
    settings = Settings(jwt_secret="unit-test-secret-key-only")
    token = create_access_token("alice", settings=settings, expires_minutes=5)
    assert decode_access_token(token, settings=settings)["sub"] == "alice"

    # Expired token
    expired = create_access_token("alice", settings=settings, expires_minutes=-1)
    with pytest.raises(AuthError):
        decode_access_token(expired, settings=settings)

    # Tampered signature
    parts = token.split(".")
    bad_sig = parts[0] + "." + parts[1] + ".invalidsignature"
    with pytest.raises(AuthError):
        decode_access_token(bad_sig, settings=settings)

    # alg=none attack
    hdr = base64.urlsafe_b64encode(json.dumps({"alg": "none"}).encode()).rstrip(b"=").decode()
    pld = base64.urlsafe_b64encode(
        json.dumps({"sub": "admin", "exp": int(time.time()) + 3600}).encode()
    ).rstrip(b"=").decode()
    with pytest.raises(AuthError):
        decode_access_token(f"{hdr}.{pld}.", settings=settings)


def test_cross_user_isolation_and_full_delete_cleanup(tmp_path: Path, monkeypatch):
    db_url = f"sqlite:///{tmp_path / 'sec.db'}"
    init_db(db_url)
    sf = get_session_factory(db_url)
    upload_dir = tmp_path / "uploads"

    settings = Settings(
        database_url=db_url,
        upload_dir=str(upload_dir),
        auth_enabled=True,
        jwt_secret="integration-test-secret",
        rq_enabled=False,
    )
    store = InMemoryStore()
    llm = MockLLM()
    cache = InMemoryCache()
    nli = MockNLI()

    import rag_app.services.claim_verification as cv

    monkeypatch.setattr(cv, "get_nli_verifier", lambda model_name=None: nli)

    def override_db():
        s = sf()
        try:
            yield s
        finally:
            s.close()

    app = create_app()
    app.dependency_overrides[get_app_settings] = lambda: settings
    app.dependency_overrides[get_app_vector_store] = lambda: store
    app.dependency_overrides[get_app_llm] = lambda: llm
    app.dependency_overrides[get_app_db] = override_db
    app.dependency_overrides[get_app_cache] = lambda: cache
    client = TestClient(app)

    alice_hdr = {"Authorization": f"Bearer {create_access_token('alice', settings=settings)}"}
    bob_hdr = {"Authorization": f"Bearer {create_access_token('bob', settings=settings)}"}

    # Unauthenticated request rejected when auth_enabled=True
    assert client.get("/api/documents").status_code == 401
    assert client.post("/api/query", json={"question": "budget?"}).status_code == 401

    # Alice uploads a PDF
    r_up = client.post(
        "/api/upload",
        headers=alice_hdr,
        files=[("files", ("alice_secret.pdf", make_pdf("Alice secret budget is 900 INR."), "application/pdf"))],
    )
    assert r_up.status_code == 200, r_up.text
    doc_id = r_up.json()["files"][0]["document_id"]
    stored_pdf = upload_dir / doc_id / "v1.pdf"
    assert stored_pdf.exists()

    # Alice asks a question (creates saved answer + claims + evidence)
    r_q = client.post(
        "/api/query/stream",
        headers=alice_hdr,
        json={"question": "What is Alice secret budget?"},
    )
    assert r_q.status_code == 200
    alice_ans = client.get("/api/answers", headers=alice_hdr).json()
    assert alice_ans["total_answers"] == 1
    answer_id = alice_ans["answers"][0]["id"]

    # Bob CANNOT list, read versions, view PDF page, query, read answers, regenerate, or delete Alice's data
    assert client.get("/api/documents", headers=bob_hdr).json()["total_documents"] == 0
    assert client.get(f"/api/documents/{doc_id}/versions", headers=bob_hdr).status_code == 403
    assert client.get(f"/api/documents/{doc_id}/pages/1", headers=bob_hdr).status_code == 403
    assert client.get(f"/api/documents/{doc_id}/comparisons", headers=bob_hdr).status_code == 403
    bob_query = client.post("/api/query", headers=bob_hdr, json={"question": "Alice secret budget?"})
    assert bob_query.status_code == 200
    assert bob_query.json()["sources"] == []
    assert bob_query.json()["retrieved_chunk_count"] == 0
    assert client.get("/api/answers", headers=bob_hdr).json()["total_answers"] == 0
    assert client.post(f"/api/answers/{answer_id}/regenerate", headers=bob_hdr).status_code == 403
    assert client.delete(f"/api/documents/{doc_id}", headers=bob_hdr).status_code == 403

    # Alice deletes her own document -> FAISS, stored PDF, DB rows all cleaned; saved answer kept as stale
    r_del = client.delete(f"/api/documents/{doc_id}", headers=alice_hdr)
    assert r_del.status_code == 200
    assert r_del.json()["deleted_chunks"] == 1
    assert not stored_pdf.exists()
    assert not (upload_dir / doc_id).exists()

    with sf() as db:
        assert db.get(DocumentRecord, doc_id) is None
        assert db.query(DocumentVersionRecord).filter_by(document_id=doc_id).count() == 0
        assert db.query(ChunkRecord).filter_by(document_id=doc_id).count() == 0
        assert db.query(VersionComparisonRecord).filter_by(document_id=doc_id).count() == 0
        assert db.query(DocumentConflictRecord).filter_by(source_document_id=doc_id).count() == 0

        # Explicit policy: saved answer is KEPT in history and marked stale
        kept = db.get(AnswerRecord, answer_id)
        assert kept is not None
        assert kept.freshness_status == "stale"
        assert kept.staleness_reason == "Source document was deleted."
