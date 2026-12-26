FROM python:3.12-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

RUN pip install --no-cache-dir \
    fastapi uvicorn python-multipart httpx \
    pydantic pydantic-settings sqlalchemy \
    pypdf pdfplumber pypdfium2 Pillow \
    langchain-core langchain-text-splitters langchain-community \
    langchain-huggingface langchain-google-genai \
    sentence-transformers faiss-cpu transformers torch numpy scipy \
    rq redis fakeredis pytest

COPY . .

RUN mkdir -p /app/faiss_index /app/uploads

EXPOSE 8000

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
