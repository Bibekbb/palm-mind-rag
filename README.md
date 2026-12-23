# Palm Mind RAG

A modular Retrieval-Augmented Generation (RAG) backend built with **FastAPI**, **Qdrant**, **PostgreSQL**, **Redis**, and **Groq LLM**.

Palm Mind RAG enables users to upload documents, retrieve relevant information through semantic search, interact with an LLM using conversational memory, and schedule interview bookings through natural language.

## Features

### 1. Document Ingestion
- Upload PDF and TXT documents.
- Extract text from uploaded documents.
- Support selectable chunking strategies.
- Generate vector embeddings using Sentence Transformers.
- Store document vectors in Qdrant.
- Maintain document metadata in PostgreSQL.

### 2. Conversational RAG
- Retrieve relevant document chunks using vector similarity search.
- Generate context-aware answers using Groq LLM.
- Implement a custom RAG pipeline without using `RetrievalQAChain`.
- Return source document references with answers.
- Support multi-turn conversations.

### 3. Conversation Memory
- Use Redis for session-based conversation memory.
- Maintain conversation context across multiple requests.
- Support follow-up questions within the same session.

### 4. Interview Booking
- Extract booking details from natural language.
- Collect candidate name, email, interview date, and time.
- Identify missing information and request it from the user.
- Support multi-turn booking completion.
- Persist booking records in PostgreSQL.
- Maintain booking status.

## Technology Stack

| Component | Technology |
|---|---|
| Backend | FastAPI |
| Programming Language | Python |
| LLM Provider | Groq |
| Chat Model | `openai/gpt-oss-120b` |
| Embedding Model | `sentence-transformers/all-MiniLM-L6-v2` |
| Vector Database | Qdrant |
| Relational Database | PostgreSQL |
| ORM | SQLAlchemy 2.0 |
| Database Migrations | Alembic |
| Conversation Memory | Redis |
| PDF Extraction | PyMuPDF |
| Validation | Pydantic v2 |
| Containerization | Docker & Docker Compose |
| Testing | Pytest |

## Architecture

```text
                 Client
                   |
                   v
              FastAPI API
                   |
          +--------+--------+
          |                 |
          v                 v
    Document API        Chat API
          |                 |
          v                 v
    Text Extraction     RAG Pipeline
          |                 |
          v                 v
      Chunking          Embeddings
          |                 |
          v                 v
      Embeddings        Qdrant Search
          |                 |
          v                 v
       Qdrant          Retrieved Context
                            |
                            v
                         Groq LLM
                            |
                 +----------+----------+
                 |                     |
                 v                     v
             Redis Memory        Booking Service
                                       |
                                       v
                                  PostgreSQL
```

## Project Structure

```text
palm-mind-rag/
├── app/
│   ├── api/
│   │   ├── ingestion.py
│   │   └── chat.py
│   ├── db/
│   │   ├── models.py
│   │   └── session.py
│   ├── schemas/
│   │   ├── booking.py
│   │   ├── chat.py
│   │   └── document.py
│   ├── services/
│   │   ├── booking.py
│   │   ├── chunker.py
│   │   ├── embeddings.py
│   │   ├── extractor.py
│   │   ├── memory.py
│   │   ├── rag.py
│   │   └── vector_store.py
│   ├── utils/
│   │   └── exceptions.py
│   ├── config.py
│   └── main.py
├── migrations/
│   └── versions/
├── tests/
├── test_files/
├── Dockerfile
├── docker-compose.yml
├── alembic.ini
├── requirements.txt
├── pytest.ini
├── .env.example
└── README.md
```

## Prerequisites

Make sure the following tools are installed:

- Python 3.12+
- Docker
- Docker Compose
- Git

A Groq API key is required for LLM responses.

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/Bibekbb/palm-mind-rag
cd palm-mind-rag
```

### 2. Create a virtual environment

```bash
python -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure environment variables

```bash
cp .env.example .env
```

Update `.env` with your configuration:

```env
APP_NAME=Palm Mind RAG
APP_VERSION=1.0.0
DEBUG=False

GROQ_API_KEY=your_groq_api_key
GROQ_BASE_URL=https://api.groq.com/openai/v1
GROQ_MODEL=openai/gpt-oss-120b

EMBEDDING_PROVIDER=local
LOCAL_EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
EMBEDDING_DIMENSION=384

QDRANT_COLLECTION=documents_local

DATABASE_URL=postgresql+asyncpg://postgres:postgres@localhost:5433/palm_mind_rag
REDIS_URL=redis://localhost:6379/0
QDRANT_URL=http://localhost:6333

CHUNK_SIZE=1000
CHUNK_OVERLAP=200
TOP_K=5
```

Use credentials and connection URLs matching your own environment. Never commit `.env` or API keys.

## Running with Docker Compose

Start the application and its supporting services:

```bash
docker compose up --build -d
```

Check running containers:

```bash
docker compose ps
```

View application logs:

```bash
docker compose logs -f app
```

Stop the services:

```bash
docker compose down
```

## Database Migrations

Apply database migrations:

```bash
alembic upgrade head
```

Check the current migration:

```bash
alembic current
```

View migration history:

```bash
alembic history
```

## API Documentation

Once the application is running, access the interactive Swagger documentation:

**http://localhost:8000/docs**

### Main Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | Application information |
| GET | `/health` | Application health check |
| POST | `/api/v1/ingest/` | Upload and process documents |
| POST | `/api/v1/chat/` | Conversational RAG and interview booking |
| GET | `/api/v1/chat/health` | Chat service health check |

### Document Ingestion

Endpoint:

```http
POST /api/v1/ingest/
```

Content type: `multipart/form-data`

Upload a PDF or TXT file with the configured chunking parameters through Swagger UI.

### Conversational RAG

Endpoint:

```http
POST /api/v1/chat/
```

Example request:

```json
{
  "message": "What is Deep Learning?",
  "session_id": "test-session-001"
}
```

Example response:

```json
{
  "session_id": "test-session-001",
  "answer": "Deep Learning is a subfield of machine learning...",
  "sources": [
    "palm_test_2.txt"
  ],
  "booking": null
}
```

### Interview Booking

Users can request an interview through natural language.

Example:

```json
{
  "message": "I want to book an interview. My name is Ram Sharma.",
  "session_id": "booking-session-001"
}
```

If booking information is incomplete, the application requests the missing details. Once all required information is available, the booking is stored in PostgreSQL.

## Running Tests

Run the complete test suite:

```bash
pytest -q
```

The project has been verified with:

```text
90 passed, 5 warnings
```

The tests cover application health, document ingestion, text extraction, chunking, embeddings, vector storage, RAG, Redis memory, chat, and booking functionality.

## Design Decisions

- **Custom RAG pipeline:** Retrieval and generation are implemented explicitly to maintain control over the retrieval workflow and context construction.
- **Local embeddings:** Sentence Transformers provides local embedding generation without requiring a separate paid embedding API.
- **Qdrant:** Dedicated vector database for semantic document retrieval.
- **Redis:** Session-based conversational memory for multi-turn interactions.
- **PostgreSQL:** Persistent storage for document metadata and interview bookings.
- **Docker Compose:** Simplifies local development and service orchestration.
- **Alembic:** Version-controlled database schema migrations.

## Future Improvements

- Authentication and authorization.
- Document deletion and re-indexing.
- Advanced retrieval and reranking.
- Booking availability and conflict detection.
- Production deployment and monitoring.
- Improved observability and structured logging.

---

**Palm Mind RAG**  
Built with FastAPI, Python, and modern AI infrastructure.
