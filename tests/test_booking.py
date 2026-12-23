from datetime import date, time, timedelta
from types import SimpleNamespace
from unittest.mock import AsyncMock
import pytest
from app.services.booking import BookingService, BookingExtraction

def make_service():
    return BookingService(client=SimpleNamespace())

def valid_details(**overrides):
    values = dict(
        is_booking_request=True,
        name="Bibek Bhattarai",
        email="bibek@example.com",
        interview_date=(date.today() + timedelta(days=2)).isoformat(),
        interview_time="14:30",
    )
    values.update(overrides)
    return BookingExtraction(**values)

def test_booking_extraction_schema_accepts_details():
    details = valid_details()
    assert details.is_booking_request is True
    assert details.email == "bibek@example.com"

def test_validate_booking_details_returns_typed_values():
    service = make_service()
    interview_date, interview_time, email = service.validate_booking_details(valid_details())
    assert isinstance(interview_date, date)
    assert isinstance(interview_time, time)
    assert str(email) == "bibek@example.com"

@pytest.mark.parametrize("overrides", [
    {"interview_date": None},
    {"interview_time": None},
    {"email": None},
    {"interview_date": "not-a-date"},
    {"interview_time": "not-a-time"},
    {"email": "invalid-email"},
])
def test_validate_booking_details_rejects_invalid_values(overrides):
    with pytest.raises(ValueError):
        make_service().validate_booking_details(valid_details(**overrides))

def test_validate_booking_rejects_past_date():
    with pytest.raises(ValueError, match="past"):
        make_service().validate_booking_details(
            valid_details(interview_date=(date.today() - timedelta(days=1)).isoformat())
        )

@pytest.mark.asyncio
async def test_extract_booking_details_uses_structured_output():
    parsed = valid_details()
    response = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(parsed=parsed))])
    create = AsyncMock(return_value=response)
    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(parse=create)))
    service = BookingService(client=client)
    result = await service.extract_booking_details("Book an interview")
    assert result == parsed
    create.assert_awaited_once()

@pytest.mark.asyncio
async def test_extract_booking_details_rejects_missing_parsed_result():
    response = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(parsed=None))])
    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(parse=AsyncMock(return_value=response))))
    service = BookingService(client=client)
    with pytest.raises(RuntimeError, match="Unable to extract"):
        await service.extract_booking_details("Book an interview")

@pytest.mark.asyncio
async def test_process_booking_non_booking_request():
    details = BookingExtraction(is_booking_request=False)
    service = make_service()
    service.extract_booking_details = AsyncMock(return_value=details)
    result = await service.process_booking(
        db=SimpleNamespace(), session_id="s1", user_message="Hello"
    )
    assert result["status"] == "not_a_booking_request"

@pytest.mark.asyncio
async def test_process_booking_reports_missing_fields():
    details = BookingExtraction(is_booking_request=True, name="Bibek")
    service = make_service()
    service.extract_booking_details = AsyncMock(return_value=details)
    result = await service.process_booking(
        db=SimpleNamespace(), session_id="s1", user_message="Book an interview"
    )
    assert result["status"] == "incomplete"
    assert set(result["missing_fields"]) == {"email", "interview_date", "interview_time"}

@pytest.mark.asyncio
async def test_create_booking_persists_and_commits():
    service = make_service()
    booking = SimpleNamespace(
        id="booking-1", name="Bibek Bhattarai", email="bibek@example.com",
        interview_date=date.today() + timedelta(days=2), interview_time=time(14, 30)
    )
    db = SimpleNamespace(
        add=lambda obj: None,
        commit=AsyncMock(),
        refresh=AsyncMock(),
        rollback=AsyncMock(),
    )
    # SQLAlchemy model construction is retained; fake DB methods accept it.
    result = await service.create_booking(db, "s1", valid_details())
    db.commit.assert_awaited_once()
    db.refresh.assert_awaited_once()
    assert result.session_id == "s1"

@pytest.mark.asyncio
async def test_create_booking_rolls_back_on_commit_error():
    service = make_service()
    db = SimpleNamespace(
        add=lambda obj: None,
        commit=AsyncMock(side_effect=RuntimeError("database failure")),
        refresh=AsyncMock(),
        rollback=AsyncMock(),
    )
    with pytest.raises(RuntimeError, match="database failure"):
        await service.create_booking(db, "s1", valid_details())
    db.rollback.assert_awaited_once()
