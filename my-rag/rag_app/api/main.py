import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from rag_app.api.routers.health import router as health_router
from rag_app.api.routers.ingestion import router as ingestion_router
from rag_app.api.routers.query import router as query_router
from rag_app.config import get_settings
from rag_app.db.session import init_db
from rag_app.vectorstores.registry import get_vector_store

ALLOWED_ORIGINS = [
    "http://localhost:3000",
    "http://127.0.0.1:3000",
    "http://localhost:5173",
    "http://127.0.0.1:5173",
]


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    os.makedirs(settings.index_dir, exist_ok=True)
    init_db(settings.database_url)

    index_file = Path(settings.index_dir) / "index.faiss"
    if index_file.exists():
        try:
            store = get_vector_store(settings)
            store.load()
        except Exception:
            # Keep startup resilient; endpoints will surface actionable errors.
            pass

    yield


def create_app() -> FastAPI:
    app = FastAPI(
        title="RAG Backend API",
        description="PDF ingestion, FAISS vector search, and Gemini-powered RAG API.",
        version="1.0.0",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=ALLOWED_ORIGINS,
        allow_origin_regex=r"https://.*\.(netlify\.app|vercel\.app)",
        allow_credentials=True,
        allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"],
        allow_headers=["*"],
    )

    @app.exception_handler(HTTPException)
    async def http_exception_handler(request: Request, exc: HTTPException):
        return JSONResponse(
            status_code=exc.status_code,
            content={"success": False, "error": exc.detail},
        )

    @app.exception_handler(RequestValidationError)
    async def validation_exception_handler(request: Request, exc: RequestValidationError):
        return JSONResponse(
            status_code=422,
            content={
                "success": False,
                "error": "Invalid request payload.",
                "details": exc.errors(),
            },
        )

    @app.exception_handler(Exception)
    async def unhandled_exception_handler(request: Request, exc: Exception):
        return JSONResponse(
            status_code=500,
            content={
                "success": False,
                "error": "An internal server error occurred.",
            },
        )

    app.include_router(health_router)
    app.include_router(ingestion_router)
    app.include_router(query_router)

    # Alias without /api prefix so GET /documents/{doc_id}/pages/{page} also works.
    from rag_app.api.routers.ingestion import get_document_page_image

    app.add_api_route(
        "/documents/{document_id}/pages/{page_number}",
        get_document_page_image,
        methods=["GET"],
        tags=["ingestion"],
    )

    return app


app = create_app()
