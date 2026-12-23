from typing import Any
from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    session_id: str = Field(min_length=1, max_length=255)
    message: str = Field(min_length=1, max_length=10000)


class ChatResponse(BaseModel):
    session_id: str
    answer: str
    sources: list[str] = Field(default_factory=list)
    booking: dict[str, Any] | None = None
