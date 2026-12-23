from types import SimpleNamespace
from unittest.mock import AsyncMock
import pytest
from app.services.rag import RAGService

@pytest.mark.asyncio
async def test_build_context_empty():
    assert "No relevant documents" in RAGService._build_context([])

@pytest.mark.asyncio
async def test_build_context_includes_source_and_text():
    context = RAGService._build_context([{"filename": "guide.pdf", "text": "RAG content"}])
    assert "guide.pdf" in context
    assert "RAG content" in context

@pytest.mark.asyncio
async def test_generate_answer_uses_retrieval_and_saves_history():
    memory = SimpleNamespace(
        get_history=AsyncMock(return_value=[]),
        save_exchange=AsyncMock(),
    )
    embeddings = SimpleNamespace(embed_text=AsyncMock(return_value=[0.1, 0.2]))
    vector_store = SimpleNamespace(search=AsyncMock(return_value=[
        {"filename": "guide.pdf", "text": "The answer is 42.", "score": 0.9}
    ]))
    completion = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="The document says 42."))])
    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=AsyncMock(return_value=completion))))
    service = RAGService(client, embeddings, vector_store, memory)
    result = await service.generate_answer("What is the answer?", "session-1")
    assert result["answer"] == "The document says 42."
    assert result["sources"] == ["guide.pdf"]
    embeddings.embed_text.assert_awaited_once_with("What is the answer?")
    vector_store.search.assert_awaited_once()
    memory.save_exchange.assert_awaited_once()

@pytest.mark.asyncio
async def test_generate_answer_rejects_blank_query():
    service = RAGService(
        SimpleNamespace(), SimpleNamespace(), SimpleNamespace(), SimpleNamespace()
    )
    with pytest.raises(ValueError, match="empty"):
        await service.generate_answer("   ", "s1")

@pytest.mark.asyncio
async def test_generate_answer_rejects_empty_llm_response():
    memory = SimpleNamespace(get_history=AsyncMock(return_value=[]), save_exchange=AsyncMock())
    embeddings = SimpleNamespace(embed_text=AsyncMock(return_value=[0.1]))
    vector_store = SimpleNamespace(search=AsyncMock(return_value=[]))
    completion = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=None))])
    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=AsyncMock(return_value=completion))))
    service = RAGService(client, embeddings, vector_store, memory)
    with pytest.raises(RuntimeError, match="empty response"):
        await service.generate_answer("question", "s1")
