import io
import json
import sys
from pathlib import Path
from types import SimpleNamespace

from fastapi.testclient import TestClient
from langchain_core.documents import Document
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

MY_RAG_DIR = Path(__file__).resolve().parent.parent
if str(MY_RAG_DIR) not in sys.path:
    sys.path.insert(0, str(MY_RAG_DIR))

from rag_app.api.deps import get_app_db, get_app_llm, get_app_vector_store
from rag_app.api.main import create_app
from rag_app.db.models import ClaimEvidenceRecord, ClaimRecord
from rag_app.db.session import get_session_factory, init_db
from rag_app.services.claim_verification import (
    NLIVerifier,
    classify_claim_scores,
    extract_atomic_claims,
    fact_check_claim,
    verify_claims,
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
    stream = DecodedStreamObject()
    stream.set_data(f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET".encode("latin-1"))
    page[NameObject("/Contents")] = writer._add_object(stream)
    buf = io.BytesIO()
    writer.write(buf)
    return buf.getvalue()


class MockLLM:
    def __init__(self, claims_json: str, stream_chunks: list[str] | None = None, fail: bool = False):
        self.claims_json = claims_json
        self.stream_chunks = stream_chunks or ["The budget is ", "500 crore INR."]
        self.fail = fail

    def stream(self, messages):
        for chunk in self.stream_chunks:
            yield SimpleNamespace(content=chunk)

    def invoke(self, messages):
        if self.fail:
            raise RuntimeError("Gemini failed")
        return SimpleNamespace(content=self.claims_json)


class MockNLI:
    def __init__(self, scores: dict[str, float], fail: bool = False):
        self.scores = scores
        self.fail = fail

    def score_pair(self, premise: str, hypothesis: str) -> dict[str, float]:
        if self.fail:
            raise RuntimeError("NLI unavailable")
        return self.scores


def test_label_order_resolved_dynamically_from_config():
    # Shuffled label orders must always map accurately
    map_a = NLIVerifier.resolve_label_map({0: "contradiction", 1: "entailment", 2: "neutral"})
    assert map_a == {"contradiction": 0, "entailment": 1, "neutral": 2}

    map_b = NLIVerifier.resolve_label_map({0: "LABEL_NEUTRAL", 1: "CONTRADICTION", 2: "ENTAILMENT"})
    assert map_b == {"neutral": 0, "contradiction": 1, "entailment": 2}


def test_fact_check_numbers_dates_units_negations():
    # Numbers mismatch
    r_num = fact_check_claim("Budget is 900 crore INR.", "Budget is 500 crore INR.")
    assert r_num.numbers_mismatch is True
    assert r_num.has_contradiction is True

    # Dates mismatch
    r_date = fact_check_claim("Launched in January 2028.", "Launched in January 2026.")
    assert r_date.dates_mismatch is True

    # Units mismatch
    r_unit = fact_check_claim("Capacity is 20 MW.", "Capacity is 12 MW.")
    assert r_unit.units_mismatch is True

    # Negation mismatch
    r_neg = fact_check_claim("Project is not funded.", "Project is funded.")
    assert r_neg.negation_mismatch is True

    # Exact match passes
    r_ok = fact_check_claim("Capacity is 12 MW.", "Pilot capacity is 12 MW.")
    assert r_ok.has_contradiction is False


def test_classify_thresholds_and_fact_override():
    ok_fact = fact_check_claim("Capacity is 12 MW.", "Capacity is 12 MW.")
    bad_fact = fact_check_claim("Capacity is 99 MW.", "Capacity is 12 MW.")

    assert (
        classify_claim_scores(
            {"entailment": 0.9, "contradiction": 0.05, "neutral": 0.05},
            ok_fact,
            entailment_threshold=0.7,
            contradiction_threshold=0.6,
        )
        == "supported"
    )
    assert (
        classify_claim_scores(
            {"entailment": 0.05, "contradiction": 0.8, "neutral": 0.15},
            ok_fact,
            entailment_threshold=0.7,
            contradiction_threshold=0.6,
        )
        == "contradicted"
    )
    # Deterministic mismatch overrides high NLI entailment (never 'supported')
    assert (
        classify_claim_scores(
            {"entailment": 0.95, "contradiction": 0.02, "neutral": 0.03},
            bad_fact,
            entailment_threshold=0.7,
            contradiction_threshold=0.6,
        )
        != "supported"
    )


def test_extract_atomic_claims_json():
    llm = MockLLM('{"claims": ["Project started in 2026.", "Capacity is 12 MW."]}')
    claims = extract_atomic_claims("Project started in 2026 with capacity 12 MW.", llm)
    assert claims == ["Project started in 2026.", "Capacity is 12 MW."]


def test_verify_claims_persists_and_fails_safe_to_unverified(tmp_path: Path):
    db_url = f"sqlite:///{tmp_path / 'verify.db'}"
    init_db(db_url)
    sf = get_session_factory(db_url)

    doc = Document(
        page_content="The budget is 500 crore INR.",
        metadata={
            "document_id": "doc-1",
            "source": "budget.pdf",
            "page": 1,
            "version_number": 1,
            "chunk_id": "doc-1_chunk_0",
            "bboxes": [{"x0": 72, "top": 60, "x1": 120, "bottom": 72, "text": "budget"}],
        },
    )

    from rag_app.services.document_service import record_answer

    with sf() as db:
        ans = record_answer(db, question="What is the budget?", answer="The budget is 500 crore INR.")
        results = verify_claims(
            answer_id=ans.id,
            answer_text="The budget is 500 crore INR.",
            retrieved_docs=[doc],
            llm=MockLLM('{"claims": ["The budget is 500 crore INR."]}'),
            nli_verifier=MockNLI({"entailment": 0.92, "contradiction": 0.02, "neutral": 0.06}),
            db=db,
        )
        assert results[0]["status"] == "supported"
        assert db.query(ClaimRecord).count() == 1
        assert db.query(ClaimEvidenceRecord).count() == 1

    # Failure in NLI must yield 'unverified', NEVER 'supported'
    fail_nli = verify_claims(
        answer_id=None,
        answer_text="The budget is 500 crore INR.",
        retrieved_docs=[doc],
        llm=MockLLM('{"claims": ["The budget is 500 crore INR."]}'),
        nli_verifier=MockNLI({}, fail=True),
    )
    assert fail_nli[0]["status"] == "unverified"

    # Failure in claim extraction LLM must yield 'unverified', NEVER 'supported'
    fail_llm = verify_claims(
        answer_id=None,
        answer_text="The budget is 500 crore INR.",
        retrieved_docs=[doc],
        llm=MockLLM("", fail=True),
        nli_verifier=MockNLI({"entailment": 0.99, "contradiction": 0.0, "neutral": 0.01}),
    )
    assert fail_llm[0]["status"] == "unverified"


def test_sse_stream_emits_verifying_and_verification_events(tmp_path: Path, monkeypatch):
    db_url = f"sqlite:///{tmp_path / 'stream.db'}"
    init_db(db_url)
    sf = get_session_factory(db_url)

    def override_db():
        s = sf()
        try:
            yield s
        finally:
            s.close()

    doc = Document(
        page_content="The budget is 500 crore INR.",
        metadata={
            "document_id": "doc-s1",
            "source": "budget.pdf",
            "page": 1,
            "version_number": 1,
            "chunk_id": "doc-s1_chunk_0",
            "bboxes": [],
        },
    )

    class Store:
        def get_version_map(self):
            return {"doc-s1": 1}

        def similarity_search(self, query, top_k=5, latest_only=True):
            return [doc]

    import rag_app.services.claim_verification as cv

    monkeypatch.setattr(
        cv,
        "get_nli_verifier",
        lambda model_name=None: MockNLI({"entailment": 0.88, "contradiction": 0.05, "neutral": 0.07}),
    )

    app = create_app()
    app.dependency_overrides[get_app_vector_store] = lambda: Store()
    app.dependency_overrides[get_app_llm] = lambda: MockLLM('{"claims": ["The budget is 500 crore INR."]}')
    app.dependency_overrides[get_app_db] = override_db
    client = TestClient(app)

    resp = client.post("/api/query/stream", json={"question": "What is the budget?"})
    assert resp.status_code == 200
    assert "text/event-stream" in resp.headers["content-type"]

    events: list[tuple[str, dict]] = []
    for block in resp.text.strip().split("\n\n"):
        ev_name = None
        ev_data = None
        for line in block.splitlines():
            if line.startswith("event:"):
                ev_name = line[6:].strip()
            elif line.startswith("data:"):
                ev_data = json.loads(line[5:].strip())
        if ev_name and ev_data is not None:
            events.append((ev_name, ev_data))

    names = [e[0] for e in events]
    assert "sources" in names
    assert "token" in names
    assert "verifying" in names
    assert "verification" in names
    assert names[-1] == "done"
    assert names.index("verifying") < names.index("verification")

    verification_payload = dict(events)["verification"]
    assert verification_payload["claims"][0]["status"] == "supported"
