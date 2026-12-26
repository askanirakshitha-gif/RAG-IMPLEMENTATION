import io
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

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
from rag_app.db.session import get_session_factory, init_db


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

    def save(self, path: str | None = None) -> None:
        pass


class MockLLM:
    def __init__(self):
        self.answer = "75% attendance is required."
        self.claims_json = '{"claims": ["75% attendance is required."]}'

    def stream(self, messages):
        yield SimpleNamespace(content=self.answer)

    def invoke(self, messages):
        if "atomic factual claims" in str(messages[0].content).lower():
            return SimpleNamespace(content=self.claims_json)
        return SimpleNamespace(content=self.answer)


class MockNLI:
    def score_pairs(self, pairs):
        out = []
        for premise, hyp in pairs:
            if "75%" in premise and "75%" in hyp:
                out.append({"entailment": 0.94, "contradiction": 0.02, "neutral": 0.04})
            elif "80%" in premise and "75%" in hyp:
                out.append({"entailment": 0.03, "contradiction": 0.93, "neutral": 0.04})
            else:
                out.append({"entailment": 0.9, "contradiction": 0.02, "neutral": 0.08})
        return out

    def score_pair(self, premise: str, hypothesis: str):
        return self.score_pairs([(premise, hypothesis)])[0]


def test_full_ui_versioning_flow_v1_ask_v2_stale_and_regenerate(tmp_path: Path, monkeypatch):
    db_url = f"sqlite:///{tmp_path / 'ui_flow.db'}"
    init_db(db_url)
    sf = get_session_factory(db_url)
    settings = Settings(
        database_url=db_url,
        upload_dir=str(tmp_path / "uploads"),
        rq_enabled=False,
    )
    store = InMemoryStore()
    llm = MockLLM()
    cache = InMemoryCache()
    nli = MockNLI()

    import rag_app.services.answer_freshness as af
    import rag_app.services.claim_verification as cv
    import rag_app.services.conflict_detection as cd

    monkeypatch.setattr(cv, "get_nli_verifier", lambda model_name=None: nli)
    monkeypatch.setattr(af, "get_nli_verifier", lambda model_name=None: nli)
    monkeypatch.setattr(cd, "get_nli_verifier", lambda model_name=None: nli)
    monkeypatch.setattr(cd, "_safe_embed", lambda texts, **kw: None)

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

    # Upload v1
    r1 = client.post(
        "/api/upload",
        files=[("files", ("policy.pdf", make_pdf("75% attendance is required."), "application/pdf"))],
    )
    assert r1.status_code == 200
    doc_id = r1.json()["files"][0]["document_id"]

    # Check version history shows v1
    rv1 = client.get(f"/api/documents/{doc_id}/versions")
    assert rv1.status_code == 200
    assert [v["version_number"] for v in rv1.json()["versions"]] == [1]

    # Ask question
    q = client.post("/api/query/stream", json={"question": "What attendance is required?"})
    assert q.status_code == 200

    # GET /api/answers returns valid saved answer
    a1 = client.get("/api/answers").json()
    assert a1["total_answers"] == 1
    assert a1["answers"][0]["freshness_status"] == "valid"
    old_id = a1["answers"][0]["id"]

    # Upload v2 using existing document_id flow
    r2 = client.post(
        "/api/upload",
        data={"document_id": doc_id},
        files=[("files", ("policy_v2.pdf", make_pdf("80% attendance is required."), "application/pdf"))],
    )
    assert r2.status_code == 200
    assert r2.json()["files"][0]["version_number"] == 2

    # Version history now shows v1 and v2
    rv2 = client.get(f"/api/documents/{doc_id}/versions")
    assert rv2.status_code == 200
    assert [v["version_number"] for v in rv2.json()["versions"]] == [1, 2]

    # Old answer is now stale
    a2 = client.get("/api/answers").json()
    old_after = next(a for a in a2["answers"] if a["id"] == old_id)
    assert old_after["freshness_status"] == "stale"

    # Regenerate keeps old answer and adds new answer
    llm.answer = "80% attendance is required."
    llm.claims_json = '{"claims": ["80% attendance is required."]}'
    regen = client.post(f"/api/answers/{old_id}/regenerate")
    assert regen.status_code == 200
    assert regen.json()["old_answer"]["superseded_by_answer_id"] == regen.json()["new_answer"]["id"]

    # GET /api/answers now has both old and new answers
    a3 = client.get("/api/answers").json()
    assert a3["total_answers"] == 2
