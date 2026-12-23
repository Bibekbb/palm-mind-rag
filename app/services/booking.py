from datetime import date, time
from typing import Any

from openai import AsyncOpenAI
from pydantic import BaseModel, EmailStr, TypeAdapter, ValidationError
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import settings
from app.db.models import Booking


class BookingExtraction(BaseModel):
    is_booking_request: bool

    name: str | None = None
    email: str | None = None
    interview_date: str | None = None
    interview_time: str | None = None


class BookingService:
    def __init__(
        self,
        client: AsyncOpenAI,
    ):
        self.client = client
        self.model = settings.GROQ_MODEL

        self.email_adapter = TypeAdapter(EmailStr)

    async def extract_booking_details(
        self,
        user_message: str,
        history: list[dict[str, str]] | None = None,
    ):
        conversation = history or []

        messages = [
            {
                "role": "system",
                "content": """
You are an interview booking information extraction assistant.

Extract interview booking details from the conversation.

Required fields:
- Name
- Email
- Interview date
- Interview time

Rules:
1. Identify whether the user wants to book an interview.
2. Use previous conversation messages when relevant.
3. Do not invent missing information.
4. Return null for information that is unavailable.
5. Normalize dates into YYYY-MM-DD when unambiguous.
6. Normalize time into 24-hour HH:MM format.
7. Resolve relative dates only when the reference date is known.
8. If the date is ambiguous, leave it null.
9. Do not assume that a booking is confirmed.
10. Extract only information explicitly provided or clearly
    established in the conversation.
""",
            }
        ]

        messages.extend(conversation)

        messages.append(
            {
                "role": "user",
                "content": user_message,
            }
        )

        response = await self.client.chat.completions.parse(
            model=self.model,
            messages=messages,
            response_format=BookingExtraction,
            temperature=0,
        )

        result = response.choices[0].message.parsed

        if result is None:
            raise RuntimeError(
                "Unable to extract booking information."
            )

        return result

    def validate_booking_details(
        self,
        details: BookingExtraction,
    ):
        if not details.interview_date:
            raise ValueError("Interview date is required.")

        if not details.interview_time:
            raise ValueError("Interview time is required.")

        if not details.email:
            raise ValueError("Email address is required.")

        try:
            interview_date = date.fromisoformat(
                details.interview_date
            )

            interview_time = time.fromisoformat(
                details.interview_time
            )

            email = self.email_adapter.validate_python(
                details.email
            )

        except (ValueError, ValidationError) as exc:
            raise ValueError(
                f"Invalid booking details: {exc}"
            ) from exc

        if interview_date < date.today():
            raise ValueError(
                "Interview date cannot be in the past."
            )

        return interview_date, interview_time, email

    async def create_booking(
        self,
        db: AsyncSession,
        session_id: str,
        details: BookingExtraction,
    ):
        if not details.is_booking_request:
            raise ValueError(
                "This is not an interview booking request."
            )

        if not details.name or len(details.name.strip()) < 2:
            raise ValueError("Valid name is required.")

        interview_date, interview_time, email = (
            self.validate_booking_details(details)
        )

        booking = Booking(
            session_id=session_id,
            name=details.name.strip(),
            email=str(email),
            interview_date=interview_date,
            interview_time=interview_time,
            status="pending",
        )

        try:
            db.add(booking)

            await db.commit()

            await db.refresh(booking)

            return booking

        except Exception:
            await db.rollback()
            raise

    async def process_booking(
        self,
        db: AsyncSession,
        session_id: str,
        user_message: str,
        history: list[dict[str, str]] | None = None,
    ):
        details = await self.extract_booking_details(
            user_message=user_message,
            history=history,
        )

        if not details.is_booking_request:
            return {
                "is_booking_request": False,
                "status": "not_a_booking_request",
                "message": "No interview booking request detected.",
            }

        missing_fields = []

        if not details.name:
            missing_fields.append("name")

        if not details.email:
            missing_fields.append("email")

        if not details.interview_date:
            missing_fields.append("interview_date")

        if not details.interview_time:
            missing_fields.append("interview_time")

        if missing_fields:
            return {
                "is_booking_request": True,
                "status": "incomplete",
                "missing_fields": missing_fields,
                "extracted_details": details.model_dump(),
                "message": (
                    "Please provide the missing booking information."
                ),
            }

        booking = await self.create_booking(
            db=db,
            session_id=session_id,
            details=details,
        )

        return {
            "is_booking_request": True,
            "status": "pending",
            "booking_id": str(booking.id),
            "name": booking.name,
            "email": booking.email,
            "interview_date": booking.interview_date.isoformat(),
            "interview_time": booking.interview_time.isoformat(),
            "message": "Your interview booking request has been saved.",
        }
