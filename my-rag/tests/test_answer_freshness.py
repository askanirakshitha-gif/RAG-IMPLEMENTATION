import io
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import fakeredis
from fastapi.testclient import TestClient
from langchain_core.documents import Document
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

MY_RAG_DIR = Path(__file__).resolve().parent.parent
if str(MY_RAG_DIR) not in sys.path:
    sys.path.insert(0, str(MY_RAG_DIR))

from rag_app.api.deps import get_app_cache, get_app_db, get_app_llm, get_app_settings, get_app_vector_store
from rag_app.api.main import create_app
from rag_app.cache.memory_cache import InMemoryCache
from rag_app.config import Settings
from rag_app.db.models import AnswerRecord, ClaimEvidenceRecord, ClaimRecord
from rag_app.db.session import get_session_factory, init_db
from rag_app.services.answer_freshness import (
    enqueue_reverification_job,
    reverify_affected_answers,
)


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


class FakeVectorStore:
    def __init__(self):
        self._lock = threading.RLock()
        self.docs: list[Document] = []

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
        hits = []
        for doc in self.docs:
            meta = doc.metadata or {}
            if latest_only and not meta.get("is_latest", True):
                continue
            hits.append(doc)
        return hits[:k]

    def mark_document_not_latest(self, document_id: str) -> int:
        count = 0
        for doc in self.docs:
            if doc.metadata.get("document_id") == document_id and doc.metadata.get("is_latest", True):
                doc.metadata["is_latest"] = False
                count += 1
        return count

    def get_version_map(self) -> dict[str, int]:
        versions: dict[str, int] = {}
        for doc in self.docs:
            doc_id = str(doc.metadata.get("document_id") or "")
            ver = int(doc.metadata.get("version_number", 1))
            if doc_id and (doc_id not in versions or ver > versions[doc_id]):
                versions[doc_id] = ver
        return versions

    def save(self, path: str | None = None) -> None:
        pass


class AttendanceMockLLM:
    def __init__(self):
        self.answer_text = "75% attendance is mandatory for exams."
        self.claims_json = '{"claims": ["75% attendance is mandatory for exams."]}'

    def stream(self, messages):
        yield SimpleNamespace(content=self.answer_text)

    def invoke(self, messages):
        # Return claims JSON when called by claim extraction prompt, else answer text.
        sys_text = str(messages[0].content).lower() if messages else ""
        if "atomic factual claims" in sys_text:
            return SimpleNamespace(content=self.claims_json)
        return SimpleNamespace(content=self.answer_text)


class DeterministicAttendanceNLI:
    """Scores entailment when % matches, contradiction when % differs."""

    def score_pairs(self, pairs: list[tuple[str, str]]) -> list[dict[str, float]]:
        results = []
        for premise, hypothesis in pairs:
            if "75%" in premise and "75%" in hypothesis:
                results.append({"entailment": 0.94, "contradiction": 0.02, "neutral": 0.04})
            elif "80%" in premise and "75%" in hypothesis:
                results.append({"entailment": 0.04, "contradiction": 0.91, "neutral": 0.05})
            elif "80%" in premise and "80%" in hypothesis:
                results.append({"entailment": 0.95, "contradiction": 0.01, "neutral": 0.04})
            else:
                results.append({"entailment": 0.2, "contradiction": 0.1, "neutral": 0.7})
        return results

    def score_pair(self, premise: str, hypothesis: str) -> dict[str, float]:
        return self.score_pairs([(premise, hypothesis)])[0]


def test_e2e_v1_75_to_v2_80_marks_old_answer_stale_and_regenerate_keeps_history(
    tmp_path: Path, monkeypatch
):
    db_url = f"sqlite:///{tmp_path / 'freshness.db'}"
    init_db(db_url)
    sf = get_session_factory(db_url)

    test_settings = Settings(
        database_url=db_url,
        upload_dir=str(tmp_path / "uploads"),
        rq_enabled=False,  # use inline path inside TestClient; RQ tested separately below
    )
    store = FakeVectorStore()
    llm = AttendanceMockLLM()
    cache = InMemoryCache()
    nli = DeterministicAttendanceNLI()

    import rag_app.services.answer_freshness as af
    import rag_app.services.claim_verification as cv

    monkeypatch.setattr(cv, "get_nli_verifier", lambda model_name=None: nli)
    monkeypatch.setattr(af, "get_nli_verifier", lambda model_name=None: nli)

    def override_db():
        s = sf()
        try:
            yield s
        finally:
            s.close()

    app = create_app()
    app.dependency_overrides[get_app_settings] = lambda: test_settings
    app.dependency_overrides[get_app_vector_store] = lambda: store
    app.dependency_overrides[get_app_llm] = lambda: llm
    app.dependency_overrides[get_app_db] = override_db
    app.dependency_overrides[get_app_cache] = lambda: cache
    client = TestClient(app)

    # 1. Upload v1 saying 75% attendance
    pdf_v1 = make_pdf("75% attendance is mandatory for exams.")
    r1 = client.post(
        "/api/upload",
        files=[("files", ("attendance_policy.pdf", pdf_v1, "application/pdf"))],
    )
    assert r1.status_code == 200, r1.text
    doc_id = r1.json()["files"][0]["document_id"]
    assert r1.json()["files"][0]["version_number"] == 1

    # 2. Ask question via streaming endpoint -> answer is saved & verified as supported
    q1 = client.post(
        "/api/query/stream",
        json={"question": "What is the mandatory attendance?", "user_id": "student-1"},
    )
    assert q1.status_code == 200
    assert "75% attendance" in q1.text

    answers_v1 = client.get("/api/answers", params={"user_id": "student-1"}).json()
    assert answers_v1["total_answers"] == 1
    old_answer_id = answers_v1["answers"][0]["id"]
    assert answers_v1["answers"][0]["freshness_status"] == "valid"

    # 3. Upload v2 saying 80% attendance (triggers comparison + re-verification job)
    pdf_v2 = make_pdf("80% attendance is mandatory for exams.")
    r2 = client.post(
        "/api/upload",
        data={"document_id": doc_id},
        files=[("files", ("attendance_policy_v2.pdf", pdf_v2, "application/pdf"))],
    )
    assert r2.status_code == 200, r2.text
    assert r2.json()["files"][0]["version_number"] == 2

    # 4. Old answer MUST now be marked stale with clear reason
    answers_after = client.get("/api/answers", params={"user_id": "student-1"}).json()
    old_after = next(a for a in answers_after["answers"] if a["id"] == old_answer_id)
    assert old_after["freshness_status"] == "stale"
    assert old_after["staleness_reason"] is not None
    assert "v2" in old_after["staleness_reason"].lower()

    # 5. Job is safe to retry (no duplicate claims or evidence rows)
    with sf() as db:
        claims_before = db.query(ClaimRecord).count()
        ev_before = db.query(ClaimEvidenceRecord).count()

    reverify_affected_answers(
        document_id=doc_id,
        new_version=2,
        database_url=db_url,
        nli_verifier=nli,
        settings=test_settings,
    )

    with sf() as db:
        assert db.query(ClaimRecord).count() == claims_before
        assert db.query(ClaimEvidenceRecord).count() == ev_before

    # 6. Regenerate answer -> old answer remains in history linked to new answer
    llm.answer_text = "80% attendance is mandatory for exams."
    llm.claims_json = '{"claims": ["80% attendance is mandatory for exams."]}'
    regen = client.post(
        f"/api/answers/{old_answer_id}/regenerate",
        params={"user_id": "student-1"},
    )
    assert regen.status_code == 200, regen.text
    regen_data = regen.json()
    assert "80%" in regen_data["new_answer"]["answer"]
    assert regen_data["old_answer"]["id"] == old_answer_id
    assert regen_data["old_answer"]["superseded_by_answer_id"] == regen_data["new_answer"]["id"]

    with sf() as db:
        assert db.query(AnswerRecord).count() == 2


def test_rq_enqueue_with_fakeredis_is_idempotent(tmp_path: Path):
    db_url = f"sqlite:///{tmp_path / 'rq.db'}"
    init_db(db_url)
    fake_redis = fakeredis.FakeStrictRedis()
    settings = Settings(database_url=db_url, rq_enabled=True, rq_queue_name="test-q")

    job1 = enqueue_reverification_job(
        document_id="doc-rq-1",
        new_version=2,
        database_url=db_url,
        settings=settings,
        redis_conn=fake_redis,
        is_async=False,
    )
    assert job1["mode"] == "rq"
    assert job1["job_id"] == "reverify-doc-rq-1-v2"

    # Re-enqueueing with the same deterministic job_id does not error
    job2 = enqueue_reverification_job(
        document_id="doc-rq-1",
        new_version=2,
        database_url=db_url,
        settings=settings,
        redis_conn=fake_redis,
        is_async=False,
    )
    assert job2["job_id"] == job1["job_id"]
