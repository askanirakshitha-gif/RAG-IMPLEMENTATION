# RAG Document Assistant

A full-stack Retrieval-Augmented Generation (RAG) application with **claim-level verification**, **document versioning**, **stale-answer detection**, and **cross-document conflict detection**.

Built with **FastAPI**, **LangChain**, **Google Gemini**, **HuggingFace (`all-MiniLM-L6-v2`)**, **FAISS + BM25 (RRF)**, **NLI (`cross-encoder/nli-deberta-v3-small`)**, **SQLAlchemy (SQLite / PostgreSQL)**, **RQ + Redis**, and **React + Vite**.

---

## Architecture

```mermaid
flowchart LR
    UI["React + Vite Frontend<br/>(localhost:5173)"] -->|Axios / SSE| API["FastAPI Backend<br/>(127.0.0.1:8000)"]

    subgraph Core["RAG & Verification Pipeline"]
        ING["PDF Ingestion<br/>(pypdf + pdfplumber)<br/>pages, bboxes, headings"]
        CHK["Chunking<br/>(RecursiveCharacterTextSplitter)<br/>token limit warnings"]
        RET["Retrieval<br/>FAISS + BM25 + RRF<br/>(+ optional CrossEncoder)"]
        GEN["Gemini LLM<br/>(SSE Streaming)"]
        VER["Claim Verification<br/>(NLI + numbers/dates/<br/>units/negations)"]
    end

    API --> ING --> CHK --> RET
    API --> GEN --> VER
    CHK --> VS[("FAISS Index<br/>faiss_index/")]
    API --> DB[("SQLite / PostgreSQL<br/>rag_app.db")]
    API --> FS[("Stored PDFs<br/>uploads/{doc_id}/v{n}.pdf")]
    API -->|New version upload| RQ["RQ Worker + Redis<br/>Compare & Re-verify"]
    RQ --> DB
```

---

## Quick Start

### Option A: Docker Compose
Ensure `my-rag/.env` exists with `LLM_CONFIG__API_KEY` set (never commit `.env`), then:

```powershell
cd my-rag
docker compose up --build
```
- Frontend: `http://localhost:5173`
- Backend API: `http://127.0.0.1:8000`
- Swagger UI: `http://127.0.0.1:8000/docs`

### Option B: Local Development (PowerShell)

**Terminal 1 – Backend:**
```powershell
cd my-rag
.\.venv\Scripts\python.exe -m uvicorn main:app --host 127.0.0.1 --port 8000 --reload
```

**Terminal 2 – Frontend:**
```powershell
cd my-rag\frontend
npm run dev
```

*(Optional) Terminal 3 – RQ Worker (when Redis is running; otherwise jobs fall back inline automatically):*
```powershell
cd my-rag
.\.venv\Scripts\python.exe -m rq worker -w rq.SimpleWorker rag-verification
```

---

## 2-Minute Demo Script (Stale-Answer Flow)

1. **Upload v1 (0:00–0:20):** Upload a PDF policy stating *"75% attendance is mandatory for exams."*
2. **Ask a question (0:20–0:45):** Ask *"What is the mandatory attendance?"*
   - Watch the answer stream live, followed by **Verifying claims…** and a green **`SUPPORTED`** badge with page link.
   - Click the claim row to open the exact PDF page with highlighted bounding boxes.
3. **Upload v2 (0:45–1:10):** Click **Upload New Version** on that document card and upload a v2 PDF stating *"80% attendance is mandatory for exams."*
   - Click **Versions** on the card to see both `v1` and `v2` preserved.
   - Click **Conflicts** in the header to inspect the side-by-side `modified` section flagging changed numbers (`75`, `80`).
4. **Watch stale detection (1:10–1:35):** Open **Answers** in the header.
   - The previous `75%` answer is now marked **`STALE`** with the reason referencing `v2`.
5. **Regenerate & compare (1:35–2:00):** Click **Regenerate**.
   - A fresh `80%` answer is generated from `v2` while the old `75%` answer remains in history.
   - Click **Compare Old vs New** to view both side by side.

---

## Evaluation Results

From `eval/run_eval.py --mode offline --compare` over 54 labelled items in `eval/dataset.json` (flagged `needs_human_review: true` for manual review):

### Retrieval Comparison
| Mode | Recall@1 | Recall@3 | Recall@5 | MRR | p50 (ms) | p95 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `dense` | 0.929 | 1.000 | 1.000 | 0.964 | 0.06 | 0.07 |
| `hybrid` | 0.929 | 1.000 | 1.000 | 0.964 | 0.22 | 0.38 |
| `hybrid_rerank` | 0.929 | 1.000 | 1.000 | 0.964 | 0.45 | 0.48 |

### Verification (Per Label, Offline Baseline)
| Label | Precision | Recall | F1 | Support |
| --- | ---: | ---: | ---: | ---: |
| `supported` | 0.833 | 0.500 | 0.625 | 20 |
| `contradicted` | 0.645 | 0.909 | 0.755 | 22 |
| `not_found` | 1.000 | 0.917 | 0.957 | 12 |

---

## Limitations

- **No OCR:** Scanned image-only PDFs return `ocr_required`.
- **First-run NLI latency:** `cross-encoder/nli-deberta-v3-small` downloads once on first live verification and runs on CPU when no GPU is present.
- **Auth toggle:** `AUTH_ENABLED` defaults to `false` for frictionless single-user local dev; enable it with a strong `JWT_SECRET` for multi-user deployments.
- **Heuristic token counting & headings:** Token warnings and PDF section headings use lightweight heuristics; verify edge-case layouts manually.
- **Eval labels pending review:** `eval/dataset.json` labels should be reviewed by hand before being treated as final benchmark ground truth.
- **Deprecation warning:** `langchain-community` FAISS import emits a sunset warning; it remains functional today.
