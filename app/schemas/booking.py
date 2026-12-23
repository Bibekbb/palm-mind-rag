
from datetime import date, time
from uuid import UUID
from pydantic import BaseModel, ConfigDict, EmailStr, Field


class BookingCreate(BaseModel):
    session_id: str = Field(min_length=1, max_length=255)
    name: str = Field(min_length=2, max_length=150)
    email: EmailStr
    interview_date: date
    interview_time: time


class BookingResponse(BaseModel):
    id: UUID
    session_id: str
    name: str
    email: EmailStr
    interview_date: date
    interview_time: time
    status: str

    model_config = ConfigDict(from_attributes=True)
