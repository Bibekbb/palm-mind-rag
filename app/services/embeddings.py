
import asyncio
from typing import Any

from openai import AsyncOpenAI
from sentence_transformers import SentenceTransformer

from app.config import settings


class EmbeddingService:
    _local_model: Any = None

    def __init__(
        self,
        client: AsyncOpenAI | None = None,
    ) -> None:
        self.client = client

        self.provider = (
            "openai"
            if client is not None
            else settings.EMBEDDING_PROVIDER.lower()
        )

        if self.provider == "openai":
            if self.client is None:
                self.client = AsyncOpenAI(
                    api_key=settings.OPENAI_API_KEY
                )

            self.model = "text-embedding-3-small"

        elif self.provider == "local":
            self.model = settings.LOCAL_EMBEDDING_MODEL

            if EmbeddingService._local_model is None:
                EmbeddingService._local_model = SentenceTransformer(
                    self.model,
                    device="cpu",
                )

        else:
            raise ValueError(
                f"Unsupported embedding provider: {self.provider}"
            )

    async def embed_text(self, text: str) -> list[float]:
        """Generate an embedding for a single text."""

        if not text.strip():
            raise ValueError("Cannot embed empty text.")

        if self.provider == "local":
            vectors = await asyncio.to_thread(
                self._encode,
                [text],
            )
            return vectors[0]

        response = await self.client.embeddings.create(
            model=self.model,
            input=text,
        )

        return response.data[0].embedding

    async def embed_texts(
        self,
        texts: list[str],
        batch_size: int = 100,
    ) -> list[list[float]]:
        """Generate embeddings for multiple texts in batches."""

        if batch_size <= 0:
            raise ValueError("batch_size must be positive.")

        if any(not text.strip() for text in texts):
            raise ValueError(
                "Input contains empty text. "
                "Remove empty chunks first."
            )

        if not texts:
            return []

        embeddings: list[list[float]] = []

        for start in range(0, len(texts), batch_size):
            batch = texts[start:start + batch_size]

            if self.provider == "local":
                batch_embeddings = await asyncio.to_thread(
                    self._encode,
                    batch,
                )

                embeddings.extend(batch_embeddings)

            else:
                response = await self.client.embeddings.create(
                    model=self.model,
                    input=batch,
                )

                ordered_data = sorted(
                    response.data,
                    key=lambda item: item.index,
                )

                embeddings.extend(
                    item.embedding
                    for item in ordered_data
                )

        return embeddings

    def _encode(
        self,
        texts: list[str],
    ) -> list[list[float]]:
        """Run local SentenceTransformer encoding."""

        vectors = self._local_model.encode(
            texts,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )

        return vectors.tolist()

    async def close(self) -> None:
        """Close the OpenAI client if one exists."""

        if self.client is not None:
            await self.client.close()
