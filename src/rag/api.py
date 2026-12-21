"""HTTP API: POST/GET /documents.

POST /documents          upload a document (pdf/md/txt/docx/doc, max 50 MB)
                         -> ingest -> store chunks -> backfill embedders
GET  /documents          list stored documents (grouped by source)
GET  /documents?query=…  search chunks (single embedder, or hybrid via embedders)

DB schema must already be migrated (rag.store.apply_migrations).
"""

import json
import os
import tempfile
from dataclasses import asdict, replace
from pathlib import Path
from typing import Annotated, Any

import psycopg
from fastapi import Depends, FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from pydantic import BaseModel

from rag.embeddings import DEFAULT_EMBEDDER_NAMES, get_embedder
from rag.ingestion.chunking import DEFAULT_CHUNK_SIZE, DEFAULT_OVERLAP
from rag.ingestion.parser import MAX_FILE_SIZE_BYTES, SUPPORTED_EXTENSIONS
from rag.ingestion.pipeline import ingest
from rag.store.backfill import backfill_embedder
from rag.store.db import connection
from rag.store.repository import insert_chunks, list_documents
from rag.store.search import hybrid_search, search_text


class ChunkOut(BaseModel):
    id: int
    source: str
    page: int | None
    text: str
    metadata: dict[str, Any]


class SearchHitOut(BaseModel):
    chunk: ChunkOut
    score: float


class DocumentSummaryOut(BaseModel):
    source: str
    chunk_count: int
    page_count: int
    min_page: int | None
    max_page: int | None


class DocumentListResponse(BaseModel):
    documents: list[DocumentSummaryOut]
    total: int
    limit: int
    offset: int


class SearchResponse(BaseModel):
    query: str
    mode: str
    embedders: list[str]
    hits: list[SearchHitOut]


class CreateDocumentResponse(BaseModel):
    source: str
    chunks: int
    chunk_ids: list[int]
    pages: int
    embedders: list[str]
    embeddings: dict[str, int]
    chunk_size: int
    overlap: int
    replace_source: bool


def get_db(request: Request) -> Any:
    with connection(request.app.state.database_url) as conn:
        yield conn


def _get_embedder_or_422(name: str):
    try:
        return get_embedder(name)
    except KeyError as error:
        raise HTTPException(status_code=422, detail=error.args[0]) from error


def _parse_metadata(raw: str | None) -> dict[str, Any]:
    if raw is None:
        return {}
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as error:
        raise HTTPException(
            status_code=422, detail=f"metadata must be valid JSON: {error}"
        ) from error
    if not isinstance(parsed, dict):
        raise HTTPException(status_code=422, detail="metadata must be a JSON object")
    return parsed


def create_app(database_url: str | None = None) -> FastAPI:
    app = FastAPI(title="rag")
    app.state.database_url = database_url

    @app.post("/documents", response_model=CreateDocumentResponse, status_code=201)
    def create_document(
        conn: Annotated[psycopg.Connection, Depends(get_db)],
        file: Annotated[UploadFile, File()],
        chunk_size: Annotated[int, Form(ge=1)] = DEFAULT_CHUNK_SIZE,
        overlap: Annotated[int, Form(ge=0)] = DEFAULT_OVERLAP,
        embedders: Annotated[list[str] | None, Form()] = None,
        replace_source: Annotated[bool, Form()] = True,
        batch_size: Annotated[int, Form(ge=1)] = 128,
        metadata: Annotated[str | None, Form()] = None,
    ) -> CreateDocumentResponse:
        filename = Path(file.filename or "").name
        suffix = Path(filename).suffix.lower()
        if suffix not in SUPPORTED_EXTENSIONS:
            supported = ", ".join(sorted(SUPPORTED_EXTENSIONS))
            raise HTTPException(
                status_code=422,
                detail=f"unsupported document type {suffix!r}; supported: {supported}",
            )
        if overlap >= chunk_size:
            raise HTTPException(status_code=422, detail="overlap must be smaller than chunk_size")
        chunk_metadata = _parse_metadata(metadata)
        embedder_names = embedders or list(DEFAULT_EMBEDDER_NAMES)
        resolved = [_get_embedder_or_422(name) for name in embedder_names]

        content = file.file.read()
        if len(content) > MAX_FILE_SIZE_BYTES:
            raise HTTPException(status_code=422, detail="file exceeds maximum size of 50 MB")

        tmp_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
                tmp_path = Path(tmp.name)
                tmp.write(content)
            try:
                chunks = ingest(tmp_path, chunk_size=chunk_size, overlap=overlap)
            except ValueError as error:
                raise HTTPException(
                    status_code=422, detail=f"could not parse document: {error}"
                ) from error
        finally:
            if tmp_path is not None:
                tmp_path.unlink(missing_ok=True)

        if not chunks:
            raise HTTPException(status_code=422, detail="no extractable text found in document")

        chunks = [
            replace(chunk, source=filename, metadata={**chunk_metadata, **chunk.metadata})
            for chunk in chunks
        ]
        chunk_ids = insert_chunks(conn, chunks, replace_source=replace_source)
        try:
            embeddings = {
                embedder.name: backfill_embedder(conn, embedder, batch_size=batch_size)
                for embedder in resolved
            }
        except RuntimeError as error:
            raise HTTPException(status_code=503, detail=str(error)) from error
        return CreateDocumentResponse(
            source=filename,
            chunks=len(chunks),
            chunk_ids=chunk_ids,
            pages=len({c.page for c in chunks if c.page is not None}),
            embedders=[e.name for e in resolved],
            embeddings=embeddings,
            chunk_size=chunk_size,
            overlap=overlap,
            replace_source=replace_source,
        )

    @app.get("/documents")
    def list_or_search_documents(
        conn: Annotated[psycopg.Connection, Depends(get_db)],
        query: Annotated[str | None, Query()] = None,
        embedder: Annotated[str, Query()] = "qwen3_embedding_0_6b",
        embedders: Annotated[list[str] | None, Query()] = None,
        k: Annotated[int, Query(ge=1, le=100)] = 10,
        candidate_k: Annotated[int | None, Query(ge=1)] = None,
        weights: Annotated[list[float] | None, Query()] = None,
        source: Annotated[str | None, Query()] = None,
        page: Annotated[int | None, Query(ge=1)] = None,
        limit: Annotated[int, Query(ge=1, le=500)] = 50,
        offset: Annotated[int, Query(ge=0)] = 0,
    ) -> DocumentListResponse | SearchResponse:
        if query is None:
            documents, total = list_documents(
                conn, source=source, page=page, limit=limit, offset=offset
            )
            return DocumentListResponse(
                documents=[DocumentSummaryOut(**asdict(d)) for d in documents],
                total=total,
                limit=limit,
                offset=offset,
            )

        if not query.strip():
            raise HTTPException(status_code=422, detail="query must not be empty")
        if page is not None:
            raise HTTPException(
                status_code=422, detail="page filter is only supported when listing documents"
            )

        try:
            if embedders:
                resolved = [_get_embedder_or_422(name) for name in embedders]
                if len(resolved) == 1:
                    hits = search_text(conn, resolved[0], query, k=k, source=source)
                    mode = resolved[0].kind
                else:
                    hits = hybrid_search(
                        conn,
                        resolved,
                        query,
                        k=k,
                        candidate_k=candidate_k,
                        weights=weights,
                        source=source,
                    )
                    mode = "hybrid"
            else:
                resolved = [_get_embedder_or_422(embedder)]
                hits = search_text(conn, resolved[0], query, k=k, source=source)
                mode = resolved[0].kind
        except ValueError as error:
            raise HTTPException(status_code=422, detail=str(error)) from error
        except RuntimeError as error:
            raise HTTPException(status_code=503, detail=str(error)) from error

        return SearchResponse(
            query=query,
            mode=mode,
            embedders=[e.name for e in resolved],
            hits=[
                SearchHitOut(chunk=ChunkOut(**asdict(hit.chunk)), score=hit.score) for hit in hits
            ],
        )

    return app


app = create_app()


def run() -> None:
    import uvicorn

    uvicorn.run(
        app,
        host=os.getenv("HOST", "127.0.0.1"),
        port=int(os.getenv("PORT", "8000")),
    )
