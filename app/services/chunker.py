
from enum import Enum


class ChunkingStrategy(str, Enum):
    FIXED = "fixed"
    RECURSIVE = "recursive"


def _validate_parameters(
    chunk_size: int,
    chunk_overlap: int,
):
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero.")

    if chunk_overlap < 0:
        raise ValueError("chunk_overlap cannot be negative.")

    if chunk_overlap >= chunk_size:
        raise ValueError(
            "chunk_overlap must be smaller than chunk_size."
        )


def fixed_size_chunking(
    text: str,
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
):
    _validate_parameters(chunk_size, chunk_overlap)

    text = text.strip()

    if not text:
        return []

    step = chunk_size - chunk_overlap

    chunks = []

    for start in range(0, len(text), step):
        chunk = text[start:start + chunk_size].strip()

        if chunk:
            chunks.append(chunk)

    return chunks


def _recursive_split(
    text: str,
    separators: list[str],
    chunk_size: int,
):
    if len(text) <= chunk_size:
        return [text] if text.strip() else []

    if not separators:
        return [
            text[i:i + chunk_size]
            for i in range(0, len(text), chunk_size)
            if text[i:i + chunk_size].strip()
        ]

    separator = separators[0]

    if separator == "":
        return [
            text[i:i + chunk_size]
            for i in range(0, len(text), chunk_size)
            if text[i:i + chunk_size].strip()
        ]

    if separator not in text:
        return _recursive_split(
            text,
            separators[1:],
            chunk_size,
        )

    parts = text.split(separator)

    splits = [
        part + separator
        for part in parts[:-1]
    ]

    if parts[-1]:
        splits.append(parts[-1])

    result = []

    for split in splits:
        if len(split) <= chunk_size:
            if split.strip():
                result.append(split)
        else:
            result.extend(
                _recursive_split(
                    split,
                    separators[1:],
                    chunk_size,
                )
            )

    return result


def recursive_chunking(
    text: str,
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
):
    _validate_parameters(chunk_size, chunk_overlap)

    text = text.strip()

    if not text:
        return []

    separators = [
        "\n\n",
        "\n",
        ". ",
        "? ",
        "! ",
        " ",
        "",
    ]

    splits = _recursive_split(
        text,
        separators,
        chunk_size,
    )

    chunks = []
    current = ""

    for piece in splits:
        if not piece.strip():
            continue

        candidate = current + piece

        if len(candidate) <= chunk_size:
            current = candidate
            continue

        if current.strip():
            chunks.append(current.strip())

        overlap_text = (
            current[-chunk_overlap:]
            if chunk_overlap > 0
            else ""
        )

        available_overlap = max(
            0,
            chunk_size - len(piece),
        )

        overlap_text = (
            overlap_text[-available_overlap:]
            if available_overlap
            else ""
        )

        current = overlap_text + piece

        if len(current) > chunk_size:
            current = current[-chunk_size:]

    if current.strip():
        chunks.append(current.strip())

    return chunks


def chunk_text(
    text: str,
    strategy: ChunkingStrategy | str,
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
):
    try:
        selected_strategy = ChunkingStrategy(strategy)
    except ValueError as exc:
        raise ValueError(
            f"Unsupported chunking strategy: {strategy}"
        ) from exc

    if selected_strategy == ChunkingStrategy.FIXED:
        return fixed_size_chunking(
            text,
            chunk_size,
            chunk_overlap,
        )

    if selected_strategy == ChunkingStrategy.RECURSIVE:
        return recursive_chunking(
            text,
            chunk_size,
            chunk_overlap,
        )

    raise ValueError("Invalid chunking strategy.")
