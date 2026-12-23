import pytest

from app.main import app
from app.api.chat import get_rag_service
from app.services.booking import BookingService


class FakeMemory:
    def __init__(self):
        self.history = []
        self.saved_exchanges = []

    async def get_history(self, session_id):
        return self.history

    async def save_exchange(
        self,
        session_id,
        user_message,
        assistant_message,
    ):
        self.saved_exchanges.append(
            {
                "session_id": session_id,
                "user_message": user_message,
                "assistant_message": assistant_message,
            }
        )


class FakeRAGService:
    def __init__(self):
        self.memory = FakeMemory()
        self.client = object()
        self.generated_queries = []

    async def generate_answer(self, query, session_id):
        self.generated_queries.append(
            {
                "query": query,
                "session_id": session_id,
            }
        )

        answer = "This is a test RAG answer."

        await self.memory.save_exchange(
            session_id=session_id,
            user_message=query,
            assistant_message=answer,
        )

        return {
            "session_id": session_id,
            "answer": answer,
            "sources": ["sample.pdf"],
            "retrieved_chunks": [],
        }


@pytest.fixture
def chat_client(client):
    """Reuse the existing TestClient and clean up the chat override."""
    yield client
    app.dependency_overrides.pop(get_rag_service, None)


@pytest.fixture(autouse=True)
def mock_booking_service(monkeypatch):
    """Prevent real OpenAI booking extraction during endpoint tests."""

    async def fake_process_booking(
        self,
        db,
        session_id,
        user_message,
        history=None,
    ):
        return {
            "is_booking_request": False,
            "status": "not_a_booking_request",
            "message": "No booking request detected.",
        }

    monkeypatch.setattr(
        BookingService,
        "process_booking",
        fake_process_booking,
    )


@pytest.fixture
def fake_rag_service():
    return FakeRAGService()


def test_chat_returns_rag_answer(
    chat_client,
    fake_rag_service,
):
    app.dependency_overrides[get_rag_service] = (
        lambda: fake_rag_service
    )

    response = chat_client.post(
        "/api/v1/chat/",
        json={
            "session_id": "test-session",
            "message": "What is this document about?",
        },
    )

    assert response.status_code == 200

    data = response.json()

    assert data["session_id"] == "test-session"
    assert data["answer"] == "This is a test RAG answer."
    assert data["sources"] == ["sample.pdf"]
    assert data["booking"] is None

    assert len(fake_rag_service.generated_queries) == 1
    assert len(fake_rag_service.memory.saved_exchanges) == 1


def test_chat_rejects_empty_message(chat_client):
    response = chat_client.post(
        "/api/v1/chat/",
        json={
            "session_id": "test-session",
            "message": "",
        },
    )

    assert response.status_code == 422


def test_chat_rejects_missing_session_id(chat_client):
    response = chat_client.post(
        "/api/v1/chat/",
        json={
            "message": "Hello",
        },
    )

    assert response.status_code == 422


def test_chat_handles_incomplete_booking(
    chat_client,
    fake_rag_service,
    monkeypatch,
):
    async def fake_process_booking(
        self,
        db,
        session_id,
        user_message,
        history=None,
    ):
        return {
            "is_booking_request": True,
            "status": "incomplete",
            "missing_fields": ["email", "interview_date"],
            "extracted_details": {
                "name": "Bibek",
                "email": None,
                "interview_date": None,
                "interview_time": "10:30",
            },
            "message": "Missing booking information.",
        }

    monkeypatch.setattr(
        BookingService,
        "process_booking",
        fake_process_booking,
    )

    app.dependency_overrides[get_rag_service] = (
        lambda: fake_rag_service
    )

    response = chat_client.post(
        "/api/v1/chat/",
        json={
            "session_id": "booking-session",
            "message": "I want to book an interview. My name is Bibek.",
        },
    )

    assert response.status_code == 200

    data = response.json()

    assert data["booking"]["status"] == "incomplete"
    assert "email address" in data["answer"]
    assert "interview date" in data["answer"]

    # Booking messages are saved directly by the chat endpoint.
    assert len(fake_rag_service.memory.saved_exchanges) == 1

    # Normal RAG must not run for a booking request.
    assert fake_rag_service.generated_queries == []


def test_chat_handles_completed_booking(
    chat_client,
    fake_rag_service,
    monkeypatch,
):
    async def fake_process_booking(
        self,
        db,
        session_id,
        user_message,
        history=None,
    ):
        return {
            "is_booking_request": True,
            "status": "pending",
            "booking_id": "booking-123",
            "name": "Bibek Bhattarai",
            "email": "bibek@example.com",
            "interview_date": "2027-01-10",
            "interview_time": "10:30:00",
            "message": "Your interview booking request has been saved.",
        }

    monkeypatch.setattr(
        BookingService,
        "process_booking",
        fake_process_booking,
    )

    app.dependency_overrides[get_rag_service] = (
        lambda: fake_rag_service
    )

    response = chat_client.post(
        "/api/v1/chat/",
        json={
            "session_id": "booking-session",
            "message": "Book my interview.",
        },
    )

    assert response.status_code == 200

    data = response.json()

    assert data["booking"]["status"] == "pending"
    assert data["booking"]["booking_id"] == "booking-123"
    assert data["booking"]["email"] == "bibek@example.com"
    assert "pending confirmation" in data["answer"]

    assert len(fake_rag_service.memory.saved_exchanges) == 1
    assert fake_rag_service.generated_queries == []


def test_chat_returns_500_when_rag_fails(
    chat_client,
    fake_rag_service,
):
    async def failing_generate_answer(query, session_id):
        raise RuntimeError("Test RAG failure")

    fake_rag_service.generate_answer = failing_generate_answer

    app.dependency_overrides[get_rag_service] = (
        lambda: fake_rag_service
    )

    response = chat_client.post(
        "/api/v1/chat/",
        json={
            "session_id": "error-session",
            "message": "Test failure handling.",
        },
    )

    assert response.status_code == 500
    assert response.json()["detail"] == (
        "Unable to process your request. Please try again."
    )