import sys
from pathlib import Path

import fakeredis
import numpy as np
from fastapi.testclient import TestClient

MY_RAG_DIR = Path(__file__).resolve().parent.parent
if str(MY_RAG_DIR) not in sys.path:
    sys.path.insert(0, str(MY_RAG_DIR))

from rag_app.api.deps import get_app_db, get_app_settings
from rag_app.api.main import create_app
from rag_app.config import Settings
from rag_app.services.auth import create_access_token
from rag_app.db.models import (
    ChunkRecord,
    DocumentConflictRecord,
    DocumentRecord,
    DocumentVersionRecord,
    VersionComparisonRecord,
)
from rag_app.db.session import get_session_factory, init_db
from rag_app.services.conflict_detection import (
    align_version_chunks,
    detect_change_flags,
    enqueue_comparison_job,
    run_version_comparison_and_conflicts,
)


def _mock_embedder(texts: list[str]) -> np.ndarray:
    """Deterministic bag-of-words style vector for offline alignment tests."""
    vocab = ["attendance", "mandatory", "exams", "deadline", "fees", "library", "hours", "policy"]
    rows = []
    for t in texts:
        low = t.lower()
        vec = [1.0 if w in low else 0.0 for w in vocab]
        if not any(vec):
            vec = [0.1] * len(vocab)
        rows.append(vec)
    return np.asarray(rows, dtype=np.float32)


class MockConflictNLI:
    def score_pair(self, premise: str, hypothesis: str) -> dict[str, float]:
        if ("75%" in premise and "80%" in hypothesis) or (
            "80%" in premise and "75%" in hypothesis
        ):
            return {"entailment": 0.03, "contradiction": 0.92, "neutral": 0.05}
        return {"entailment": 0.85, "contradiction": 0.05, "neutral": 0.1}


def test_detect_change_flags_numbers_dates_and_obligations():
    old = "Students must submit fees by January 15, 2026. Fee is 5000 INR."
    new = "Students may submit fees by February 20, 2026. Fee is 6500 INR."
    flags = detect_change_flags(old, new)
    assert "5000" in flags["changed_numbers"] and "6500" in flags["changed_numbers"]
    assert any("january" in d for d in flags["changed_dates"])
    assert any("february" in d for d in flags["changed_dates"])
    assert "must" in flags["changed_obligations"]
    assert "may" in flags["changed_obligations"]


def test_align_version_chunks_classifies_added_removed_modified():
    old_chunks = [
        ChunkRecord(
            id="o1", document_id="d1", version_id="v1", version_number=1,
            chunk_index=0, section_heading="Attendance Policy",
            content="Students must maintain 75% attendance for exams.",
        ),
        ChunkRecord(
            id="o2", document_id="d1", version_id="v1", version_number=1,
            chunk_index=1, section_heading="Library Hours",
            content="Library hours are 9 AM to 6 PM.",
        ),
    ]
    new_chunks = [
        ChunkRecord(
            id="n1", document_id="d1", version_id="v2", version_number=2,
            chunk_index=0, section_heading="Attendance Policy",
            content="Students shall maintain 80% attendance for exams.",
        ),
        ChunkRecord(
            id="n2", document_id="d1", version_id="v2", version_number=2,
            chunk_index=1, section_heading="Fee Deadline",
            content="Semester fees may not be delayed past March 2026.",
        ),
    ]
    aligned = align_version_chunks(old_chunks, new_chunks, embedder=_mock_embedder)
    by_type = {item["change_type"]: item for item in aligned}
    assert set(by_type.keys()) == {"modified", "removed", "added"}
    assert "75" in by_type["modified"]["changed_numbers"]
    assert "80" in by_type["modified"]["changed_numbers"]
    assert "must" in by_type["modified"]["changed_obligations"]
    assert "shall" in by_type["modified"]["changed_obligations"]


def test_cross_document_conflict_and_confirm_dismiss_api(tmp_path: Path):
    db_url = f"sqlite:///{tmp_path / 'conflicts.db'}"
    init_db(db_url)
    sf = get_session_factory(db_url)
    settings = Settings(database_url=db_url, rq_enabled=False, auth_enabled=True, jwt_secret="conflict-test-secret")

    with sf() as db:
        db.add(DocumentRecord(id="doc-a", source="policy_a.pdf", user_id="u1", latest_version=2))
        db.add(DocumentVersionRecord(id="doc-a-v1", document_id="doc-a", version_number=1, total_pages=1))
        db.add(DocumentVersionRecord(id="doc-a-v2", document_id="doc-a", version_number=2, total_pages=1))
        db.add(ChunkRecord(
            id="a-v1-0", document_id="doc-a", version_id="doc-a-v1", version_number=1,
            chunk_index=0, page_number=1, section_heading="Attendance",
            content="Students must maintain 75% attendance for exams.",
        ))
        db.add(ChunkRecord(
            id="a-v2-0", document_id="doc-a", version_id="doc-a-v2", version_number=2,
            chunk_index=0, page_number=2, section_heading="Attendance",
            content="Students must maintain 80% attendance for exams.",
        ))

        # Unrelated document saying 75% -> should be flagged as possible_conflict
        db.add(DocumentRecord(id="doc-b", source="handbook_b.pdf", user_id="u1", latest_version=1))
        db.add(DocumentVersionRecord(id="doc-b-v1", document_id="doc-b", version_number=1, total_pages=1))
        db.add(ChunkRecord(
            id="b-v1-0", document_id="doc-b", version_id="doc-b-v1", version_number=1,
            chunk_index=0, page_number=4, section_heading="Exams",
            content="Students must have 75% attendance for exams.",
        ))
        db.commit()

    # Run job twice to verify retry safety / idempotency
    res1 = run_version_comparison_and_conflicts(
        document_id="doc-a",
        new_version=2,
        database_url=db_url,
        embedder=_mock_embedder,
        nli_verifier=MockConflictNLI(),
        settings=settings,
        chain_freshness=False,
    )
    res2 = run_version_comparison_and_conflicts(
        document_id="doc-a",
        new_version=2,
        database_url=db_url,
        embedder=_mock_embedder,
        nli_verifier=MockConflictNLI(),
        settings=settings,
        chain_freshness=False,
    )
    assert res1["comparisons"] == 1 and res1["conflicts"] == 1
    assert res2["comparisons"] == 1 and res2["conflicts"] == 1

    with sf() as db:
        assert db.query(VersionComparisonRecord).count() == 1
        assert db.query(DocumentConflictRecord).count() == 1

    def override_db():
        s = sf()
        try:
            yield s
        finally:
            s.close()

    app = create_app()
    app.dependency_overrides[get_app_db] = override_db
    app.dependency_overrides[get_app_settings] = lambda: settings
    client = TestClient(app)

    u1_hdr = {"Authorization": f"Bearer {create_access_token('u1', settings=settings)}"}
    other_hdr = {"Authorization": f"Bearer {create_access_token('other-user', settings=settings)}"}

    rc = client.get("/api/documents/doc-a/comparisons", headers=u1_hdr)
    assert rc.status_code == 200
    assert rc.json()["changes"][0]["change_type"] == "modified"

    rl = client.get("/api/conflicts", headers=u1_hdr)
    assert rl.status_code == 200
    conflict = rl.json()["conflicts"][0]
    assert conflict["label"] == "possible_conflict"
    assert conflict["status"] == "pending"

    # Confirm conflict
    r_confirm = client.post(
        f"/api/conflicts/{conflict['id']}/review",
        headers=u1_hdr,
        json={"status": "confirmed"},
    )
    assert r_confirm.status_code == 200
    assert r_confirm.json()["status"] == "confirmed"

    # Other user cannot view or review
    r_forbidden = client.post(
        f"/api/conflicts/{conflict['id']}/review",
        headers=other_hdr,
        json={"status": "dismissed"},
    )
    assert r_forbidden.status_code == 403

    # Dismiss conflict
    r_dismiss = client.post(
        f"/api/conflicts/{conflict['id']}/review",
        headers=u1_hdr,
        json={"status": "dismissed"},
    )
    assert r_dismiss.status_code == 200
    assert r_dismiss.json()["status"] == "dismissed"


def test_rq_comparison_job_enqueue_with_fakeredis(tmp_path: Path):
    db_url = f"sqlite:///{tmp_path / 'rq_cmp.db'}"
    init_db(db_url)
    fake_redis = fakeredis.FakeStrictRedis()
    settings = Settings(database_url=db_url, rq_enabled=True, rq_queue_name="cmp-q")
    job = enqueue_comparison_job(
        document_id="doc-x",
        new_version=2,
        database_url=db_url,
        settings=settings,
        redis_conn=fake_redis,
        is_async=False,
    )
    assert job["mode"] == "rq"
    assert job["job_id"] == "compare-doc-x-v2"
