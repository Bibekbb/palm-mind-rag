
from contextlib import asynccontextmanager
from fastapi import FastAPI
from app.config import settings
from app.api.ingestion import router as ingestion_router
from app.api.chat import router as chat_router


@asynccontextmanager
async def lifespan(app: FastAPI):
    print("Starting Palm Mind RAG API...")

    yield

    print("Shutting down Palm Mind RAG API...")


app = FastAPI(
    title=settings.APP_NAME,
    version=settings.APP_VERSION,
    description="Document-powered Conversational RAG API",
    lifespan=lifespan,
)


app.include_router(
    ingestion_router,
    prefix="/api/v1",
    tags=["Document Ingestion"],
)

app.include_router(
    chat_router,
    prefix="/api/v1",
    tags=["Conversational RAG"],
)


@app.get("/", tags=["Health"])
async def root():
    return {
        "application": settings.APP_NAME,
        "status": "running",
        "version": settings.APP_VERSION,
    }


@app.get("/health", tags=["Health"])
async def health():
    return {"status": "healthy"}
