"""Re-index script to backfill existing FAISS documents into SQLite versioning tables.

Run from ``my-rag/``:
    .\\.venv\\Scripts\\python.exe scripts/reindex.py
"""

import json
import sys
import uuid
from pathlib import Path

MY_RAG_DIR = Path(__file__).resolve().parent.parent
if str(MY_RAG_DIR) not in sys.path:
    sys.path.insert(0, str(MY_RAG_DIR))

from rag_app.config import get_settings
from rag_app.core.chunking import estimate_token_count
from rag_app.db.models import ChunkRecord, DocumentRecord, DocumentVersionRecord
from rag_app.db.session import get_session_factory, init_db
from rag_app.vectorstores.faiss_store import FAISSVectorStore


def reindex_existing_store(
    *,
    index_dir: str | None = None,
    database_url: str | None = None,
    embedding_model: str | None = None,
    vector_store: FAISSVectorStore | None = None,
) -> dict[str, int]:
    settings = get_settings()
    resolved_index_dir = index_dir or settings.index_dir
    resolved_db_url = database_url or settings.database_url
    resolved_model = embedding_model or settings.embedding_model

    init_db(resolved_db_url)
    session = get_session_factory(resolved_db_url)()

    store = vector_store
    if store is None:
        index_file = Path(resolved_index_dir) / "index.faiss"
        if not index_file.exists():
            session.close()
            return {"documents": 0, "versions": 0, "chunks": 0}
        store = FAISSVectorStore(
            embedding_model=resolved_model,
            index_dir=resolved_index_dir,
            top_k=settings.top_k,
        )
        store.load()

    docstore_dict = getattr(store.store.docstore, "_dict", {}) if store.store else {}
    grouped: dict[str, list] = {}
    for doc in docstore_dict.values():
        meta = getattr(doc, "metadata", {}) or {}
        doc_id = str(meta.get("document_id") or uuid.uuid4())
        meta.setdefault("document_id", doc_id)
        meta.setdefault("version_number", 1)
        meta.setdefault("is_latest", True)
        meta.setdefault("bboxes", [])
        meta.setdefault("section_heading", None)
        grouped.setdefault(doc_id, []).append(doc)

    docs_added = 0
    versions_added = 0
    chunks_added = 0

    try:
        for doc_id, docs in grouped.items():
            first_meta = docs[0].metadata or {}
            source = str(first_meta.get("source") or "unknown")
            total_pages = first_meta.get("total_pages") or 0

            existing_doc = session.get(DocumentRecord, doc_id)
            if existing_doc is None:
                existing_doc = DocumentRecord(
                    id=doc_id,
                    source=source,
                    latest_version=1,
                )
                session.add(existing_doc)
                session.flush()
                docs_added += 1

            version_id = f"{doc_id}_v1"
            existing_ver = session.get(DocumentVersionRecord, version_id)
            if existing_ver is None:
                existing_ver = DocumentVersionRecord(
                    id=version_id,
                    document_id=doc_id,
                    version_number=1,
                    total_pages=int(total_pages),
                    empty_pages=0,
                    status="reindexed",
                )
                session.add(existing_ver)
                session.flush()
                versions_added += 1

            for idx, doc in enumerate(docs):
                meta = doc.metadata or {}
                chunk_id = str(meta.get("chunk_id") or f"{doc_id}_chunk_{idx}")
                meta["chunk_id"] = chunk_id
                meta["version_id"] = version_id

                if session.get(ChunkRecord, chunk_id) is None:
                    token_count = int(
                        meta.get("token_count")
                        or estimate_token_count(doc.page_content or "")
                    )
                    session.add(
                        ChunkRecord(
                            id=chunk_id,
                            document_id=doc_id,
                            version_id=version_id,
                            version_number=int(meta.get("version_number", 1)),
                            chunk_index=int(meta.get("chunk_index", idx)),
                            total_chunks=int(meta.get("total_chunks", len(docs))),
                            page_number=(
                                meta.get("page")
                                if isinstance(meta.get("page"), int)
                                else None
                            ),
                            section_heading=meta.get("section_heading"),
                            bboxes_json=json.dumps(meta.get("bboxes") or []),
                            content=doc.page_content or "",
                            token_count=token_count,
                            exceeds_token_limit=bool(
                                meta.get("exceeds_token_limit", False)
                            ),
                        )
                    )
                    chunks_added += 1

        session.commit()
        if store.store is not None:
            store.save(resolved_index_dir)
    finally:
        session.close()

    return {
        "documents": docs_added,
        "versions": versions_added,
        "chunks": chunks_added,
    }


if __name__ == "__main__":
    summary = reindex_existing_store()
    print(f"Re-index complete: {summary}")
