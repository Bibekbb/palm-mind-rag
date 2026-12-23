from types import SimpleNamespace
from unittest.mock import AsyncMock
import pytest
from app.services.embeddings import EmbeddingService

@pytest.mark.asyncio
async def test_embed_text_calls_openai():
    client = SimpleNamespace(embeddings=SimpleNamespace(create=AsyncMock(
        return_value=SimpleNamespace(data=[SimpleNamespace(embedding=[0.1, 0.2])])
    )))
    service = EmbeddingService(client=client)
    result = await service.embed_text("hello")
    assert result == [0.1, 0.2]
    client.embeddings.create.assert_awaited_once()

@pytest.mark.asyncio
async def test_embed_text_rejects_blank():
    service = EmbeddingService(client=SimpleNamespace())
    with pytest.raises(ValueError, match="empty"):
        await service.embed_text("  ")

@pytest.mark.asyncio
async def test_embed_texts_batches_and_orders_results():
    def response_for(batch):
        # Deliberately return out of order to verify index sorting.
        return SimpleNamespace(data=[
            SimpleNamespace(index=i, embedding=[float(i)])
            for i in reversed(range(len(batch)))
        ])
    create = AsyncMock(side_effect=lambda **kwargs: response_for(kwargs["input"]))
    client = SimpleNamespace(embeddings=SimpleNamespace(create=create))
    service = EmbeddingService(client=client)
    result = await service.embed_texts(["a", "b", "c"], batch_size=2)
    assert result == [[0.0], [1.0], [0.0]]
    assert create.await_count == 2

@pytest.mark.asyncio
async def test_embed_texts_empty_input():
    service = EmbeddingService(client=SimpleNamespace())
    assert await service.embed_texts([]) == []

@pytest.mark.asyncio
async def test_embed_texts_rejects_bad_batch_size():
    service = EmbeddingService(client=SimpleNamespace())
    with pytest.raises(ValueError, match="batch_size"):
        await service.embed_texts(["hello"], batch_size=0)

@pytest.mark.asyncio
async def test_embed_texts_rejects_blank_chunk():
    service = EmbeddingService(client=SimpleNamespace())
    with pytest.raises(ValueError, match="empty text"):
        await service.embed_texts(["hello", " "])
