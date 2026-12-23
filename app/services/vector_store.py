import uuid
from typing import Any

from qdrant_client import AsyncQdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    MatchValue,
    PointStruct,
    VectorParams,
)

from app.config import settings


class QdrantVectorStore:
    """Async Qdrant vector database service."""

    def __init__(
        self,
        client: AsyncQdrantClient | None = None,
    ) -> None:
        self.client = client or AsyncQdrantClient(
            url=settings.QDRANT_URL
        )

        self.collection_name = settings.QDRANT_COLLECTION
        self.vector_size = settings.EMBEDDING_DIMENSION

    async def ensure_collection(self) -> None:
        """Create collection if it does not exist."""

        exists = await self.client.collection_exists(
            collection_name=self.collection_name
        )

        if not exists:
            await self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=VectorParams(
                    size=self.vector_size,
                    distance=Distance.COSINE,
                ),
            )

    async def upsert_chunks(
        self,
        document_id: str,
        filename: str,
        chunks: list[str],
        embeddings: list[list[float]],
    ) -> int:
        """Store document chunks and embeddings."""

        if len(chunks) != len(embeddings):
            raise ValueError(
                "Chunks and embeddings count must match."
            )

        if not chunks:
            return 0

        for index, vector in enumerate(embeddings):
            if len(vector) != self.vector_size:
                raise ValueError(
                    f"Expected vector dimension {self.vector_size}, "
                    f"received {len(vector)} at index {index}."
                )

        await self.ensure_collection()

        points: list[PointStruct] = []

        for index, (chunk, vector) in enumerate(
            zip(chunks, embeddings)
        ):
            point_id = str(
                uuid.uuid5(
                    uuid.NAMESPACE_URL,
                    f"{document_id}:{index}",
                )
            )

            points.append(
                PointStruct(
                    id=point_id,
                    vector=vector,
                    payload={
                        "document_id": document_id,
                        "filename": filename,
                        "chunk_index": index,
                        "text": chunk,
                    },
                )
            )

        await self.client.upsert(
            collection_name=self.collection_name,
            points=points,
            wait=True,
        )

        return len(points)

    async def search(
        self,
        query_vector: list[float],
        top_k: int = 5,
        score_threshold: float | None = None,
    ) -> list[dict[str, Any]]:
        """Retrieve the most relevant document chunks."""

        if top_k <= 0:
            raise ValueError("top_k must be positive.")

        if len(query_vector) != self.vector_size:
            raise ValueError(
                f"Invalid query vector dimension. "
                f"Expected {self.vector_size}, "
                f"received {len(query_vector)}."
            )

        await self.ensure_collection()

        response = await self.client.query_points(
            collection_name=self.collection_name,
            query=query_vector,
            limit=top_k,
            with_payload=True,
            score_threshold=score_threshold,
        )

        results: list[dict[str, Any]] = []

        for point in response.points:
            payload = point.payload or {}

            results.append(
                {
                    "text": payload.get("text", ""),
                    "document_id": payload.get("document_id"),
                    "filename": payload.get("filename"),
                    "chunk_index": payload.get("chunk_index"),
                    "score": point.score,
                }
            )

        return results

    async def delete_document(
        self,
        document_id: str,
    ) -> None:
        """Delete all chunks associated with a document."""

        await self.client.delete(
            collection_name=self.collection_name,
            points_selector=Filter(
                must=[
                    FieldCondition(
                        key="document_id",
                        match=MatchValue(value=document_id),
                    )
                ]
            ),
            wait=True,
        )

    async def close(self) -> None:
        """Close Qdrant client."""

        await self.client.close()