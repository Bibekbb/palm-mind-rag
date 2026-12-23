from datetime import datetime
from uuid import UUID

from pydantic import BaseModel, ConfigDict


class DocumentIngestionResponse(BaseModel):
    document_id: UUID
    filename: str
    total_chunks: int
    chunking_strategy: str
    status: str


class DocumentResponse(BaseModel):
    id: UUID
    filename: str
    file_type: str
    file_size: int
    total_chunks: int
    chunking_strategy: str
    status: str
    created_at: datetime

    model_config = ConfigDict(from_attributes=True)
