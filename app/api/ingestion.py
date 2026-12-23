from typing import Annotated
from uuid import uuid4

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import Document
from app.db.session import get_db
from app.schemas.document import DocumentIngestionResponse
from app.services.chunker import chunk_text
from app.services.embeddings import EmbeddingService
from app.services.extractor import (
    DocumentExtractionError,
    extract_text,
)
from app.services.vector_store import QdrantVectorStore


router = APIRouter(prefix="/ingest")


async def get_embedding_service():
    service = EmbeddingService()
    try:
        yield service
    finally:
        await service.close()


async def get_vector_store():
    store = QdrantVectorStore()
    try:
        yield store
    finally:
        await store.close()


@router.get("/health")
async def ingestion_health():
    return {
        "service": "ingestion",
        "status": "ready",
    }


@router.post(
    "/",
    response_model=DocumentIngestionResponse,
)
async def upload_document(
    file: Annotated[UploadFile, File(...)],
    db: Annotated[AsyncSession, Depends(get_db)],
    embedding_service: Annotated[
        EmbeddingService,
        Depends(get_embedding_service),
    ],
    vector_store: Annotated[
        QdrantVectorStore,
        Depends(get_vector_store),
    ],
    chunking_strategy: Annotated[str, Form()] = "recursive",
    chunk_size: Annotated[int, Form()] = 1000,
    chunk_overlap: Annotated[int, Form()] = 200,
):
    allowed_extensions = (".pdf", ".txt")

    if (
        not file.filename
        or not file.filename.lower().endswith(allowed_extensions)
    ):
        raise HTTPException(
            status_code=400,
            detail="Only PDF and TXT files are supported.",
        )

    if chunking_strategy not in ("fixed", "recursive"):
        raise HTTPException(
            status_code=400,
            detail="Strategy must be fixed or recursive.",
        )

    if (
        chunk_size <= 0
        or chunk_overlap < 0
        or chunk_overlap >= chunk_size
    ):
        raise HTTPException(
            status_code=400,
            detail="Invalid chunk size or overlap.",
        )

    content = await file.read()

    if not content:
        raise HTTPException(
            status_code=400,
            detail="Uploaded file is empty.",
        )

    filename = file.filename

    try:
        extracted_text = extract_text(
            content=content,
            filename=filename,
        )

        chunks = chunk_text(
            text=extracted_text,
            strategy=chunking_strategy,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )

        if not chunks:
            raise DocumentExtractionError(
                "No text chunks could be generated."
            )

    except (DocumentExtractionError, ValueError) as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc),
        ) from exc

    document_id = uuid4()

    try:
        embeddings = await embedding_service.embed_texts(chunks)

        if len(embeddings) != len(chunks):
            raise ValueError(
                "Embedding count does not match chunk count."
            )

    except Exception as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Embedding generation failed: {exc}",
        ) from exc

    try:
        await vector_store.upsert_chunks(
            document_id=str(document_id),
            filename=filename,
            chunks=chunks,
            embeddings=embeddings,
        )

    except Exception as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Vector storage failed: {exc}",
        ) from exc

    document = Document(
        id=document_id,
        filename=filename,
        file_type=filename.rsplit(".", 1)[-1].lower(),
        file_size=len(content),
        total_chunks=len(chunks),
        chunking_strategy=chunking_strategy,
        status="processed",
        metadata_json={
            "content_length": len(extracted_text),
            "chunk_size": chunk_size,
            "chunk_overlap": chunk_overlap,
        },
    )

    try:
        db.add(document)
        await db.commit()

    except Exception as exc:
        await db.rollback()

        try:
            await vector_store.delete_document(
                str(document_id)
            )
        except Exception:
            pass

        raise HTTPException(
            status_code=500,
            detail="Failed to save document metadata.",
        ) from exc

    return DocumentIngestionResponse(
        document_id=document_id,
        filename=filename,
        total_chunks=len(chunks),
        chunking_strategy=chunking_strategy,
        status="processed",
    )
