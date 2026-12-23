
def test_root_endpoint(client):
    response = client.get("/")

    assert response.status_code == 200

    body = response.json()
    assert body["status"] == "running"
    assert body["application"] == "Palm Mind RAG"
    assert body["version"] == "1.0.0"


def test_global_health_endpoint(client):
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "healthy"}


def test_ingestion_health_endpoint(client):
    response = client.get("/api/v1/ingest/health")

    assert response.status_code == 200
    assert response.json() == {
        "service": "ingestion",
        "status": "ready",
    }


def test_chat_health_endpoint(client):
    response = client.get("/api/v1/chat/health")

    assert response.status_code == 200

    body = response.json()
    assert body["service"] == "chat"
    assert body["status"] == "ready"
    assert body["llm_provider"] == "groq"
    assert body["model"] == "openai/gpt-oss-120b"
