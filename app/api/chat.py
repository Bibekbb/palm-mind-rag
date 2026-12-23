
import logging
from typing import Annotated, AsyncGenerator

from fastapi import APIRouter, Depends, HTTPException
from openai import AsyncOpenAI
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import settings
from app.db.session import get_db
from app.schemas.chat import ChatRequest, ChatResponse
from app.services.booking import BookingService
from app.services.embeddings import EmbeddingService
from app.services.memory import RedisChatMemory
from app.services.rag import RAGService
from app.services.vector_store import QdrantVectorStore

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/chat")


async def get_rag_service() -> AsyncGenerator[RAGService, None]:
    """Create and manage resources required by the RAG service."""

    if not settings.GROQ_API_KEY:
        raise RuntimeError("GROQ_API_KEY is not configured.")

    client = AsyncOpenAI(
        api_key=settings.GROQ_API_KEY,
        base_url=settings.GROQ_BASE_URL,
    )

    embedding_service = EmbeddingService()
    vector_store = QdrantVectorStore()
    memory = RedisChatMemory()

    service = RAGService(
        client=client,
        embedding_service=embedding_service,
        vector_store=vector_store,
        memory=memory,
    )

    try:
        yield service

    finally:
        await client.close()
        await embedding_service.close()
        await vector_store.close()
        await memory.close()


@router.get("/health")
async def chat_health():
    return {
        "service": "chat",
        "status": "ready",
        "llm_provider": "groq",
        "model": settings.GROQ_MODEL,
    }


@router.post("/", response_model=ChatResponse)
async def chat(
    request: ChatRequest,
    db: Annotated[AsyncSession, Depends(get_db)],
    rag_service: Annotated[RAGService, Depends(get_rag_service)],
):
    session_id = request.session_id
    user_message = request.message.strip()

    if not user_message:
        raise HTTPException(
            status_code=400,
            detail="Message cannot be empty.",
        )

    history = await rag_service.memory.get_history(session_id)

    try:
        booking_service = BookingService(
            client=rag_service.client,
        )

        booking_result = await booking_service.process_booking(
            db=db,
            session_id=session_id,
            user_message=user_message,
            history=history,
        )

        if booking_result["is_booking_request"]:
            status = booking_result["status"]

            if status == "incomplete":
                missing_fields = booking_result["missing_fields"]

                field_labels = {
                    "name": "your full name",
                    "email": "your email address",
                    "interview_date": "your preferred interview date",
                    "interview_time": "your preferred interview time",
                }

                missing_labels = [
                    field_labels.get(field, field)
                    for field in missing_fields
                ]

                answer = (
                    "I'd be happy to help you schedule an interview. "
                    "Please provide "
                    + ", ".join(missing_labels)
                    + "."
                )

            elif status == "pending":
                answer = (
                    "Your interview booking request has been saved "
                    "successfully. It is currently pending confirmation.\n\n"
                    f"Name: {booking_result['name']}\n"
                    f"Email: {booking_result['email']}\n"
                    f"Date: {booking_result['interview_date']}\n"
                    f"Time: {booking_result['interview_time']}"
                )

            else:
                answer = booking_result.get(
                    "message",
                    "I couldn't process your booking request.",
                )

            await rag_service.memory.save_exchange(
                session_id=session_id,
                user_message=user_message,
                assistant_message=answer,
            )

            return ChatResponse(
                session_id=session_id,
                answer=answer,
                sources=[],
                booking=booking_result,
            )

        result = await rag_service.generate_answer(
            query=user_message,
            session_id=session_id,
        )

        return ChatResponse(
            session_id=session_id,
            answer=result["answer"],
            sources=result["sources"],
            booking=None,
        )

    except HTTPException:
        raise

    except ValueError as exc:
        logger.warning("Invalid chat or booking request: %s", exc)

        raise HTTPException(
            status_code=400,
            detail=str(exc),
        ) from exc

    except Exception as exc:
        logger.exception("Chat request failed.")

        raise HTTPException(
            status_code=500,
            detail="Unable to process your request. Please try again.",
        ) from exc
