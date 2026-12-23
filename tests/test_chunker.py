import pytest
from app.services.chunker import (
    ChunkingStrategy, fixed_size_chunking, recursive_chunking, chunk_text
)

@pytest.mark.parametrize("function", [fixed_size_chunking, recursive_chunking])
def test_empty_text_returns_empty_list(function):
    assert function("") == []
    assert function("   ") == []

def test_fixed_chunking_respects_max_size():
    text = "abcdefghij" * 10
    chunks = fixed_size_chunking(text, chunk_size=20, chunk_overlap=5)
    assert chunks
    assert all(len(chunk) <= 20 for chunk in chunks)

def test_fixed_chunking_overlap():
    text = "abcdefghijklmnopqrstuvwxyz"
    chunks = fixed_size_chunking(text, chunk_size=10, chunk_overlap=3)
    assert chunks[0][-3:] == chunks[1][:3]

def test_fixed_chunking_covers_text():
    text = "abcdefghijklmnopqrstuvwxyz"
    chunks = fixed_size_chunking(text, chunk_size=10, chunk_overlap=0)
    assert "".join(chunks) == text

def test_recursive_chunking_respects_max_size():
    text = ("First sentence. Second sentence.\n\n" * 20).strip()
    chunks = recursive_chunking(text, chunk_size=40, chunk_overlap=5)
    assert chunks
    assert all(len(chunk) <= 40 for chunk in chunks)

@pytest.mark.parametrize("function", [fixed_size_chunking, recursive_chunking])
@pytest.mark.parametrize("size,overlap", [(0, 0), (-1, 0), (10, -1), (10, 10), (10, 11)])
def test_invalid_chunk_parameters(function, size, overlap):
    with pytest.raises(ValueError):
        function("some text", chunk_size=size, chunk_overlap=overlap)

def test_chunk_text_accepts_enum_and_string():
    text = "A " * 30
    assert chunk_text(text, ChunkingStrategy.FIXED, 10, 2)
    assert chunk_text(text, "recursive", 10, 2)

def test_chunk_text_rejects_unknown_strategy():
    with pytest.raises(ValueError, match="Unsupported chunking strategy"):
        chunk_text("hello", "unknown")

def test_recursive_chunking_long_unbroken_text():
    text = "x" * 250
    chunks = recursive_chunking(text, chunk_size=50, chunk_overlap=10)
    assert chunks
    assert all(len(chunk) <= 50 for chunk in chunks)
