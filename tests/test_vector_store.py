from types import SimpleNamespace
from unittest.mock import AsyncMock
import pytest
from app.services.vector_store import QdrantVectorStore

@pytest.mark.asyncio
async def test_upsert_chunks_returns_count():
    client = SimpleNamespace(
        collection_exists=AsyncMock(return_value=True),
        upsert=AsyncMock(),
    )
    store = QdrantVectorStore(client=client)
    store.vector_size = 2
    count = await store.upsert_chunks("doc-1", "a.txt", ["one", "two"], [[0.1, 0.2], [0.3, 0.4]])
    assert count == 2
    client.upsert.assert_awaited_once()

@pytest.mark.asyncio
async def test_upsert_empty_chunks_returns_zero():
    client = SimpleNamespace()
    store = QdrantVectorStore(client=client)
    assert await store.upsert_chunks("doc-1", "a.txt", [], []) == 0

@pytest.mark.asyncio
async def test_upsert_rejects_mismatched_lengths():
    store = QdrantVectorStore(client=SimpleNamespace())
    with pytest.raises(ValueError, match="count must match"):
        await store.upsert_chunks("doc-1", "a.txt", ["one"], [])

@pytest.mark.asyncio
async def test_upsert_rejects_wrong_vector_dimension():
    client = SimpleNamespace(collection_exists=AsyncMock(return_value=True), upsert=AsyncMock())
    store = QdrantVectorStore(client=client)
    store.vector_size = 3
    with pytest.raises(ValueError, match="Expected vector dimension"):
        await store.upsert_chunks("doc-1", "a.txt", ["one"], [[0.1, 0.2]])

@pytest.mark.asyncio
async def test_search_rejects_invalid_dimension():
    store = QdrantVectorStore(client=SimpleNamespace())
    store.vector_size = 3
    with pytest.raises(ValueError, match="dimension"):
        await store.search([0.1, 0.2])

@pytest.mark.asyncio
async def test_search_rejects_nonpositive_top_k():
    store = QdrantVectorStore(client=SimpleNamespace())
    with pytest.raises(ValueError, match="positive"):
        await store.search([0.0] * 1536, top_k=0)

@pytest.mark.asyncio
async def test_search_maps_qdrant_payload():
    point = SimpleNamespace(payload={"text": "hello", "filename": "a.txt", "document_id": "d1", "chunk_index": 0}, score=0.9)
    client = SimpleNamespace(
        collection_exists=AsyncMock(return_value=True),
        query_points=AsyncMock(return_value=SimpleNamespace(points=[point])),
    )
    store = QdrantVectorStore(client=client)
    result = await store.search([0.0] * 384, top_k=1)
    assert result[0]["text"] == "hello"
    assert result[0]["filename"] == "a.txt"
    assert result[0]["score"] == 0.9

@pytest.mark.asyncio
async def test_delete_document_calls_qdrant():
    client = SimpleNamespace(delete=AsyncMock())
    store = QdrantVectorStore(client=client)
    await store.delete_document("doc-1")
    client.delete.assert_awaited_once()

@pytest.mark.asyncio
async def test_close_closes_client():
    client = SimpleNamespace(close=AsyncMock())
    store = QdrantVectorStore(client=client)
    await store.close()
    client.close.assert_awaited_once()
