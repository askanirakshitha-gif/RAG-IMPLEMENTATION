import json
import logging
import os

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from fastapi.responses import JSONResponse, Response
from sqlalchemy import select
from sqlalchemy.orm import Session

logger = logging.getLogger(__name__)

from rag_app.api.deps import (
    faiss_write_lock,
    get_app_cache,
    get_app_db,
    get_app_llm,
    get_app_settings,
    get_app_vector_store,
    get_current_user,
)
from rag_app.api.schemas import (
    ConflictItem,
    ConflictListResponse,
    ConflictReviewRequest,
    DeleteDocumentResponse,
    DocumentInfo,
    DocumentListResponse,
    DocumentVersionInfo,
    DocumentVersionsResponse,
    UploadedFileResult,
    UploadResponse,
    VersionChangeItem,
    VersionComparisonResponse,
)
from rag_app.cache.base import BaseCache
from rag_app.config import Settings
from rag_app.core.chunking import chunk_documents
from rag_app.core.ingestion import (
    PDFIngestionError,
    extract_text_from_image,
    ingest_and_chunk_pdf,
    is_image_filename,
)
from rag_app.db.models import (
    DocumentConflictRecord,
    DocumentRecord,
    VersionComparisonRecord,
)
from rag_app.services.conflict_detection import enqueue_comparison_job, review_conflict
from rag_app.services.document_service import (
    compute_file_hash,
    create_or_version_document,
    delete_document_records,
    list_document_versions,
    save_chunks,
)
from rag_app.services.pdf_render import (
    delete_document_pdfs,
    get_pdf_version_path,
    render_pdf_page_png,
    save_pdf_version,
)
from rag_app.vectorstores.base import BaseVectorStore

router = APIRouter(prefix="/api", tags=["ingestion"])


@router.post("/upload", response_model=UploadResponse)
async def upload_pdfs(
    files: list[UploadFile] = File(...),
    document_id: str | None = Form(default=None),
    settings: Settings = Depends(get_app_settings),
    vector_store: BaseVectorStore = Depends(get_app_vector_store),
    db: Session = Depends(get_app_db),
    cache: BaseCache = Depends(get_app_cache),
    current_user: str | None = Depends(get_current_user),
):
    max_mb = settings.max_upload_size_mb
    max_bytes = max_mb * 1024 * 1024

    if document_id and len(files) > 1:
        raise HTTPException(
            status_code=400,
            detail="Uploading a new version accepts only one PDF file at a time.",
        )

    results: list[UploadedFileResult] = []
    succeeded = 0
    failed = 0

    for upload in files:
        raw_name = upload.filename or "unknown"
        safe_name = os.path.basename(raw_name).strip() or "unknown"
        try:
            content = await upload.read(max_bytes + 1)

            if len(content) > max_bytes:
                raise PDFIngestionError(
                    f"PDF file exceeds the maximum allowed size of {max_mb} MB.",
                    code="file_too_large",
                )

            if is_image_filename(safe_name):
                llm = get_app_llm(settings)
                ingestion = extract_text_from_image(
                    content=content,
                    filename=safe_name,
                    llm=llm,
                    max_file_size_mb=max_mb,
                    document_id=document_id,
                )
                chunks = chunk_documents(
                    ingestion.documents,
                    max_tokens=settings.embedding_max_tokens,
                )
            else:
                ingestion, chunks = ingest_and_chunk_pdf(
                    content=content,
                    filename=safe_name,
                    max_file_size_mb=max_mb,
                    document_id=document_id,
                    max_tokens=settings.embedding_max_tokens,
                )

            is_success = ingestion.status in {"success", "partial"}
            if not is_success:
                failed += 1
                results.append(
                    UploadedFileResult(
                        success=False,
                        filename=ingestion.filename,
                        document_id=ingestion.document_id,
                        total_pages=ingestion.total_pages,
                        extracted_char_count=ingestion.extracted_char_count,
                        empty_pages=ingestion.empty_pages,
                        chunk_count=0,
                        extraction_status=ingestion.status,
                        message=ingestion.message,
                        error=ingestion.message,
                    )
                )
                continue

            file_hash = compute_file_hash(content)
            doc_record, ver_record, is_new_version = create_or_version_document(
                db,
                filename=ingestion.filename,
                total_pages=ingestion.total_pages,
                empty_pages=ingestion.empty_pages,
                status=ingestion.status,
                file_hash=file_hash,
                document_id=document_id,
                user_id=current_user,
            )

            for idx, chunk in enumerate(chunks):
                chunk.metadata["document_id"] = doc_record.id
                chunk.metadata["version_id"] = ver_record.id
                chunk.metadata["version_number"] = ver_record.version_number
                chunk.metadata["is_latest"] = True
                if current_user is not None:
                    chunk.metadata["user_id"] = current_user
                if ver_record.version_number > 1:
                    chunk.metadata["chunk_id"] = (
                        f"{doc_record.id}_v{ver_record.version_number}_chunk_{idx}"
                    )
                else:
                    chunk.metadata["chunk_id"] = f"{doc_record.id}_chunk_{idx}"

            token_warning_count = sum(
                1 for c in chunks if c.metadata.get("exceeds_token_limit")
            )

            if chunks:
                save_chunks(db, document=doc_record, version=ver_record, chunks=chunks)
                with faiss_write_lock:
                    if is_new_version and hasattr(
                        vector_store, "mark_document_not_latest"
                    ):
                        vector_store.mark_document_not_latest(doc_record.id)
                    vector_store.add_documents(chunks)
                    vector_store.save()

            if not is_image_filename(safe_name):
                save_pdf_version(
                    content,
                    upload_dir=settings.upload_dir,
                    document_id=doc_record.id,
                    version_number=ver_record.version_number,
                )

            db.commit()
            cache.clear()
            succeeded += 1

            if is_new_version:
                enqueue_comparison_job(
                    document_id=doc_record.id,
                    new_version=ver_record.version_number,
                    settings=settings,
                )

            results.append(
                UploadedFileResult(
                    success=True,
                    filename=ingestion.filename,
                    document_id=doc_record.id,
                    version_id=ver_record.id,
                    version_number=ver_record.version_number,
                    total_pages=ingestion.total_pages,
                    extracted_char_count=ingestion.extracted_char_count,
                    empty_pages=ingestion.empty_pages,
                    chunk_count=len(chunks),
                    token_warning_count=token_warning_count,
                    extraction_status=ingestion.status,
                    message=ingestion.message,
                )
            )
        except LookupError as exc:
            db.rollback()
            failed += 1
            results.append(
                UploadedFileResult(
                    success=False,
                    filename=safe_name,
                    extraction_status="document_not_found",
                    error=str(exc),
                )
            )
        except PermissionError as exc:
            db.rollback()
            failed += 1
            results.append(
                UploadedFileResult(
                    success=False,
                    filename=safe_name,
                    extraction_status="forbidden",
                    error=str(exc),
                )
            )
        except PDFIngestionError as exc:
            db.rollback()
            failed += 1
            results.append(
                UploadedFileResult(
                    success=False,
                    filename=safe_name,
                    extraction_status=exc.code,
                    error=exc.message,
                )
            )
        except Exception as exc:
            db.rollback()
            logger.exception("File upload/indexing failed for '%s'", safe_name)
            failed += 1
            results.append(
                UploadedFileResult(
                    success=False,
                    filename=safe_name,
                    extraction_status="processing_error",
                    error=f"Failed to process and index file ({type(exc).__name__}): {str(exc)[:180]}",
                )
            )
        finally:
            await upload.close()

    response = UploadResponse(
        success=(succeeded > 0 and failed == 0),
        total_files=len(files),
        succeeded=succeeded,
        failed=failed,
        files=results,
    )

    if succeeded == 0 and failed > 0:
        return JSONResponse(status_code=400, content=response.model_dump())

    return response


@router.get("/documents", response_model=DocumentListResponse)
async def list_documents(
    db: Session = Depends(get_app_db),
    current_user: str | None = Depends(get_current_user),
) -> DocumentListResponse:
    """List documents directly from SQLite so /api/documents never blocks on loading embeddings."""
    from sqlalchemy import func

    from rag_app.db.models import ChunkRecord, DocumentVersionRecord
    from rag_app.vectorstores import registry as vs_registry

    stmt = select(DocumentRecord).order_by(DocumentRecord.updated_at.desc())
    if current_user is not None:
        stmt = stmt.where(DocumentRecord.user_id == current_user)
    db_docs = list(db.scalars(stmt).all())

    by_id: dict[str, DocumentInfo] = {}
    for doc in db_docs:
        latest_ver = db.scalars(
            select(DocumentVersionRecord)
            .where(
                DocumentVersionRecord.document_id == doc.id,
                DocumentVersionRecord.version_number == doc.latest_version,
            )
            .limit(1)
        ).first()
        chunk_count = int(
            db.scalar(
                select(func.count(ChunkRecord.id)).where(
                    ChunkRecord.document_id == doc.id,
                    ChunkRecord.version_number == doc.latest_version,
                )
            )
            or 0
        )
        by_id[doc.id] = DocumentInfo(
            document_id=doc.id,
            source=doc.source,
            total_pages=latest_ver.total_pages if latest_ver else None,
            chunk_count=chunk_count,
        )

    # If a vector store is already loaded in memory, include any legacy docs not yet in SQLite
    # (never trigger lazy HuggingFace model download during listing, and skip 'unknown' entries).
    store = vs_registry._vector_store_instance
    if current_user is None and store is not None and hasattr(store, "list_documents"):
        for item in store.list_documents():
            did = str(item.get("document_id") or "").strip()
            src = str(item.get("source") or "").strip()
            if (
                did
                and did.lower() != "unknown"
                and src
                and src.lower() != "unknown"
                and did not in by_id
            ):
                by_id[did] = DocumentInfo(**item)

    docs = list(by_id.values())
    return DocumentListResponse(total_documents=len(docs), documents=docs)


@router.get(
    "/documents/{document_id}/versions",
    response_model=DocumentVersionsResponse,
)
async def get_document_versions(
    document_id: str,
    db: Session = Depends(get_app_db),
    current_user: str | None = Depends(get_current_user),
) -> DocumentVersionsResponse:
    cleaned_id = document_id.strip()
    doc = db.get(DocumentRecord, cleaned_id)
    if doc is None:
        raise HTTPException(
            status_code=404,
            detail=f"No versions found for document '{cleaned_id}'.",
        )
    if current_user is not None and doc.user_id != current_user:
        raise HTTPException(
            status_code=403, detail="Not authorized to view this document."
        )

    versions = list_document_versions(db, cleaned_id, user_id=current_user)
    if not versions:
        raise HTTPException(
            status_code=404,
            detail=f"No versions found for document '{cleaned_id}'.",
        )

    return DocumentVersionsResponse(
        document_id=cleaned_id,
        total_versions=len(versions),
        versions=[
            DocumentVersionInfo(
                version_id=v.id,
                document_id=v.document_id,
                version_number=v.version_number,
                total_pages=v.total_pages,
                empty_pages=v.empty_pages,
                status=v.status,
                created_at=v.created_at.isoformat(),
            )
            for v in versions
        ],
    )


@router.get("/documents/{document_id}/pages/{page_number}")
async def get_document_page_image(
    document_id: str,
    page_number: int,
    version: int | None = None,
    source: str | None = None,
    settings: Settings = Depends(get_app_settings),
    db: Session = Depends(get_app_db),
    current_user: str | None = Depends(get_current_user),
) -> Response:
    cleaned_id = document_id.strip()
    doc = db.get(DocumentRecord, cleaned_id)

    # Fallback for legacy FAISS chunks indexed under an older document_id before SQLite persistence.
    if doc is None and source:
        safe_source = os.path.basename(source.strip())
        if safe_source:
            stmt = (
                select(DocumentRecord)
                .where(DocumentRecord.source == safe_source)
                .order_by(DocumentRecord.updated_at.desc())
            )
            if current_user is not None:
                stmt = stmt.where(DocumentRecord.user_id == current_user)
            doc = db.scalars(stmt).first()

    if doc is None:
        raise HTTPException(
            status_code=404,
            detail="Document record not found. Please re-upload this PDF so its original file can be stored.",
        )
    if current_user is not None and doc.user_id != current_user:
        raise HTTPException(
            status_code=403, detail="Not authorized to view this document."
        )

    target_version = version or doc.latest_version
    try:
        pdf_path = get_pdf_version_path(
            upload_dir=settings.upload_dir,
            document_id=doc.id,
            version_number=target_version,
        )
        png_bytes, pdf_w, pdf_h = render_pdf_page_png(pdf_path, page_number)
    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=404,
            detail="Stored PDF file is missing on disk for this document version.",
        ) from exc
    except IndexError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return Response(
        content=png_bytes,
        media_type="image/png",
        headers={
            "X-Page-Width": str(pdf_w),
            "X-Page-Height": str(pdf_h),
            "X-Document-Version": str(target_version),
            "Access-Control-Expose-Headers": "X-Page-Width, X-Page-Height, X-Document-Version",
        },
    )


@router.delete("/documents/{document_id}", response_model=DeleteDocumentResponse)
async def delete_document(
    document_id: str,
    settings: Settings = Depends(get_app_settings),
    vector_store: BaseVectorStore = Depends(get_app_vector_store),
    db: Session = Depends(get_app_db),
    cache: BaseCache = Depends(get_app_cache),
    current_user: str | None = Depends(get_current_user),
) -> DeleteDocumentResponse:
    cleaned_id = document_id.strip()
    if not cleaned_id:
        raise HTTPException(status_code=400, detail="Document ID cannot be empty.")

    if not hasattr(vector_store, "delete_document"):
        raise HTTPException(
            status_code=501,
            detail="Configured vector store does not support document deletion.",
        )

    doc_row = db.get(DocumentRecord, cleaned_id)
    if current_user is not None and doc_row is not None and doc_row.user_id != current_user:
        raise HTTPException(
            status_code=403, detail="Not authorized to delete this document."
        )

    with faiss_write_lock:
        try:
            deleted_chunks = vector_store.delete_document(cleaned_id)
        except Exception:
            logger.exception("FAISS delete failed for '%s'", cleaned_id)
            deleted_chunks = 0

    db_summary = delete_document_records(db, cleaned_id)
    pdfs_removed = delete_document_pdfs(
        upload_dir=settings.upload_dir,
        document_id=cleaned_id,
    )

    if deleted_chunks == 0 and db_summary["documents_deleted"] == 0 and pdfs_removed == 0:
        raise HTTPException(
            status_code=404,
            detail=f"Document '{cleaned_id}' was not found in the index.",
        )

    cache.clear()
    return DeleteDocumentResponse(
        success=True,
        document_id=cleaned_id,
        deleted_chunks=deleted_chunks,
        message=(
            f"Deleted document '{cleaned_id}' ({deleted_chunks} chunk(s), "
            f"{pdfs_removed} PDF file(s) removed; "
            f"{db_summary['answers_marked_stale']} saved answer(s) marked stale)."
        ),
    )


@router.get(
    "/documents/{document_id}/comparisons",
    response_model=VersionComparisonResponse,
)
async def get_document_comparisons(
    document_id: str,
    db: Session = Depends(get_app_db),
    current_user: str | None = Depends(get_current_user),
) -> VersionComparisonResponse:
    cleaned_id = document_id.strip()
    doc = db.get(DocumentRecord, cleaned_id)
    if doc is None:
        raise HTTPException(status_code=404, detail="Document not found.")
    if current_user is not None and doc.user_id != current_user:
        raise HTTPException(
            status_code=403, detail="Not authorized to view this document."
        )

    rows = list(
        db.scalars(
            select(VersionComparisonRecord)
            .where(VersionComparisonRecord.document_id == cleaned_id)
            .order_by(VersionComparisonRecord.created_at.desc())
        ).all()
    )
    items = [
        VersionChangeItem(
            id=r.id,
            document_id=r.document_id,
            old_version=r.old_version,
            new_version=r.new_version,
            change_type=r.change_type,
            section_heading=r.section_heading,
            old_page=r.old_page,
            new_page=r.new_page,
            old_text=r.old_text,
            new_text=r.new_text,
            similarity_score=r.similarity_score,
            changed_numbers=json.loads(r.changed_numbers_json or "[]"),
            changed_dates=json.loads(r.changed_dates_json or "[]"),
            changed_obligations=json.loads(r.changed_obligations_json or "[]"),
            created_at=r.created_at.isoformat(),
        )
        for r in rows
    ]
    return VersionComparisonResponse(
        document_id=cleaned_id,
        total_changes=len(items),
        changes=items,
    )


def _to_conflict_item(r) -> ConflictItem:
    return ConflictItem(
        id=r.id,
        label=r.label,
        status=r.status,
        source_document_id=r.source_document_id,
        source_name=r.source_name,
        source_version=r.source_version,
        source_page=r.source_page,
        source_text=r.source_text,
        target_document_id=r.target_document_id,
        target_name=r.target_name,
        target_version=r.target_version,
        target_page=r.target_page,
        target_text=r.target_text,
        nli_contradiction_score=r.nli_contradiction_score,
        number_mismatch=r.number_mismatch,
        reason=r.reason,
        created_at=r.created_at.isoformat(),
        reviewed_at=r.reviewed_at.isoformat() if r.reviewed_at else None,
    )


@router.get("/conflicts", response_model=ConflictListResponse)
async def list_conflicts(
    status: str | None = None,
    db: Session = Depends(get_app_db),
    current_user: str | None = Depends(get_current_user),
) -> ConflictListResponse:
    stmt = select(DocumentConflictRecord).order_by(
        DocumentConflictRecord.created_at.desc()
    )
    if status:
        stmt = stmt.where(DocumentConflictRecord.status == status.strip().lower())

    rows = list(db.scalars(stmt).all())
    if current_user is not None:
        allowed_doc_ids = {
            d.id
            for d in db.scalars(
                select(DocumentRecord).where(DocumentRecord.user_id == current_user)
            ).all()
        }
        rows = [
            r
            for r in rows
            if r.source_document_id in allowed_doc_ids
            and r.target_document_id in allowed_doc_ids
        ]

    return ConflictListResponse(
        total_conflicts=len(rows),
        conflicts=[_to_conflict_item(r) for r in rows],
    )


@router.post("/conflicts/{conflict_id}/review", response_model=ConflictItem)
async def review_document_conflict(
    conflict_id: str,
    payload: ConflictReviewRequest,
    db: Session = Depends(get_app_db),
    current_user: str | None = Depends(get_current_user),
) -> ConflictItem:
    try:
        record = review_conflict(
            db,
            conflict_id=conflict_id,
            status=payload.status,
            user_id=current_user,
        )
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return _to_conflict_item(record)
