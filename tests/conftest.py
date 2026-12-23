import os

os.environ.setdefault("OPENAI_API_KEY", "test-openai-key")
os.environ.setdefault(
    "DATABASE_URL",
    "postgresql+asyncpg://test:test@localhost:5432/test_db",
)
os.environ.setdefault("REDIS_URL", "redis://localhost:6379/15")
os.environ.setdefault("QDRANT_URL", "http://localhost:6333")

import pytest
from fastapi.testclient import TestClient
from unittest.mock import AsyncMock

from app.main import app
from app.api.ingestion import (
    get_embedding_service,
    get_vector_store,
)
from app.db.session import get_db


class FakeEmbeddingService:
    async def embed_texts(self, texts):
        return [
            [0.1] * 1536
            for _ in texts
        ]


class FakeVectorStore:
    def __init__(self):
        self.documents = {}

    async def upsert_chunks(
        self,
        document_id,
        filename,
        chunks,
        embeddings,
    ):
        self.documents[document_id] = {
            "filename": filename,
            "chunks": chunks,
            "embeddings": embeddings,
        }
        return len(chunks)

    async def delete_document(self, document_id):
        self.documents.pop(document_id, None)


class FakeDatabase:
    def __init__(self):
        self.documents = []
        self.committed = False

    def add(self, document):
        self.documents.append(document)

    async def commit(self):
        self.committed = True

    async def rollback(self):
        self.committed = False



@pytest.fixture
def fake_db():
    return FakeDatabase()


@pytest.fixture
def fake_vector_store():
    return FakeVectorStore()


@pytest.fixture
def client(fake_db, fake_vector_store):
    async def override_get_db():
        yield fake_db

    async def override_embedding_service():
        yield FakeEmbeddingService()

    async def override_vector_store():
        yield fake_vector_store

    app.dependency_overrides[get_db] = override_get_db
    app.dependency_overrides[
        get_embedding_service
    ] = override_embedding_service
    app.dependency_overrides[
        get_vector_store
    ] = override_vector_store

    with TestClient(app) as test_client:
        yield test_client

    app.dependency_overrides.clear()
