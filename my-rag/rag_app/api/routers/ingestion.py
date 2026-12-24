import os

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile
from fastapi.responses import JSONResponse

from rag_app.api.deps import faiss_write_lock, get_app_settings, get_app_vector_store
from rag_app.api.schemas import (
    DeleteDocumentResponse,
    DocumentInfo,
    DocumentListResponse,
    UploadedFileResult,
    UploadResponse,
)
from rag_app.config import Settings
from rag_app.core.ingestion import PDFIngestionError, ingest_and_chunk_pdf
from rag_app.vectorstores.base import BaseVectorStore

router = APIRouter(prefix="/api", tags=["ingestion"])


@router.post("/upload", response_model=UploadResponse)
async def upload_pdfs(
    files: list[UploadFile] = File(...),
    settings: Settings = Depends(get_app_settings),
    vector_store: BaseVectorStore = Depends(get_app_vector_store),
):
    max_mb = settings.max_upload_size_mb
    max_bytes = max_mb * 1024 * 1024

    results: list[UploadedFileResult] = []
    succeeded = 0
    failed = 0

    for upload in files:
        raw_name = upload.filename or "unknown"
        safe_name = os.path.basename(raw_name).strip() or "unknown"
        try:
            # Read at most max_bytes + 1 to avoid loading unbounded uploads into memory.
            content = await upload.read(max_bytes + 1)

            if len(content) > max_bytes:
                raise PDFIngestionError(
                    f"PDF file exceeds the maximum allowed size of {max_mb} MB.",
                    code="file_too_large",
                )

            ingestion, chunks = ingest_and_chunk_pdf(
                content=content,
                filename=safe_name,
                max_file_size_mb=max_mb,
            )

            is_success = ingestion.status in {"success", "partial"}
            if is_success and chunks:
                with faiss_write_lock:
                    vector_store.add_documents(chunks)
                    vector_store.save()
                succeeded += 1
            elif is_success:
                succeeded += 1
            else:
                failed += 1

            results.append(
                UploadedFileResult(
                    success=is_success,
                    filename=ingestion.filename,
                    document_id=ingestion.document_id,
                    total_pages=ingestion.total_pages,
                    extracted_char_count=ingestion.extracted_char_count,
                    empty_pages=ingestion.empty_pages,
                    chunk_count=len(chunks),
                    extraction_status=ingestion.status,
                    message=ingestion.message,
                    error=ingestion.message if not is_success else None,
                )
            )
        except PDFIngestionError as exc:
            failed += 1
            results.append(
                UploadedFileResult(
                    success=False,
                    filename=safe_name,
                    extraction_status=exc.code,
                    error=exc.message,
                )
            )
        except Exception:
            failed += 1
            results.append(
                UploadedFileResult(
                    success=False,
                    filename=safe_name,
                    extraction_status="processing_error",
                    error="Failed to process and index the uploaded PDF file.",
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
    vector_store: BaseVectorStore = Depends(get_app_vector_store),
) -> DocumentListResponse:
    if not hasattr(vector_store, "list_documents"):
        return DocumentListResponse(total_documents=0, documents=[])

    docs = [DocumentInfo(**item) for item in vector_store.list_documents()]
    return DocumentListResponse(total_documents=len(docs), documents=docs)


@router.delete("/documents/{document_id}", response_model=DeleteDocumentResponse)
async def delete_document(
    document_id: str,
    vector_store: BaseVectorStore = Depends(get_app_vector_store),
) -> DeleteDocumentResponse:
    cleaned_id = document_id.strip()
    if not cleaned_id:
        raise HTTPException(status_code=400, detail="Document ID cannot be empty.")

    if not hasattr(vector_store, "delete_document"):
        raise HTTPException(
            status_code=501,
            detail="Configured vector store does not support document deletion.",
        )

    with faiss_write_lock:
        deleted_chunks = vector_store.delete_document(cleaned_id)

    if deleted_chunks == 0:
        raise HTTPException(
            status_code=404,
            detail=f"Document '{cleaned_id}' was not found in the index.",
        )

    return DeleteDocumentResponse(
        success=True,
        document_id=cleaned_id,
        deleted_chunks=deleted_chunks,
        message=f"Deleted document '{cleaned_id}' and rebuilt index ({deleted_chunks} chunk(s) removed).",
    )
