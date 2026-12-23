def test_upload_valid_txt_processes_document(
    client,
    fake_db,
    fake_vector_store,
):
    content = b"Palm Mind RAG test content"

    response = client.post(
        "/api/v1/ingest/",
        files={
            "file": (
                "notes.txt",
                content,
                "text/plain",
            )
        },
        data={
            "chunking_strategy": "recursive",
            "chunk_size": "100",
            "chunk_overlap": "20",
        },
    )

    assert response.status_code == 200

    body = response.json()

    assert body["filename"] == "notes.txt"
    assert body["total_chunks"] >= 1
    assert body["chunking_strategy"] == "recursive"
    assert body["status"] == "processed"

    assert fake_db.committed is True
    assert len(fake_db.documents) == 1

    document = fake_db.documents[0]

    assert document.filename == "notes.txt"
    assert document.file_size == len(content)
    assert document.file_type == "txt"
    assert document.status == "processed"

    assert body["document_id"] in fake_vector_store.documents


def test_upload_valid_pdf_bytes_rejects_invalid_pdf(client):
    response = client.post(
        "/api/v1/ingest/",
        files={
            "file": (
                "sample.pdf",
                b"%PDF-test",
                "application/pdf",
            )
        },
    )

    assert response.status_code == 400
    assert "Failed to extract PDF text" in response.json()["detail"]


def test_upload_rejects_unsupported_extension(client):
    response = client.post(
        "/api/v1/ingest/",
        files={
            "file": (
                "notes.docx",
                b"content",
                "application/octet-stream",
            )
        },
    )

    assert response.status_code == 400
    assert response.json()["detail"] == (
        "Only PDF and TXT files are supported."
    )


def test_upload_rejects_invalid_strategy(client):
    response = client.post(
        "/api/v1/ingest/",
        files={
            "file": (
                "notes.txt",
                b"content",
                "text/plain",
            )
        },
        data={
            "chunking_strategy": "semantic",
        },
    )

    assert response.status_code == 400
    assert "Strategy must be fixed or recursive" in (
        response.json()["detail"]
    )


import pytest


@pytest.mark.parametrize(
    "size,overlap",
    [
        ("0", "0"),
        ("100", "-1"),
        ("100", "100"),
    ],
)
def test_upload_rejects_invalid_chunk_settings(
    client,
    size,
    overlap,
):
    response = client.post(
        "/api/v1/ingest/",
        files={
            "file": (
                "notes.txt",
                b"content",
                "text/plain",
            )
        },
        data={
            "chunk_size": size,
            "chunk_overlap": overlap,
        },
    )

    assert response.status_code == 400
    assert "Invalid chunk size or overlap" in (
        response.json()["detail"]
    )


def test_upload_rejects_empty_file(client):
    response = client.post(
        "/api/v1/ingest/",
        files={
            "file": (
                "empty.txt",
                b"",
                "text/plain",
            )
        },
    )

    assert response.status_code == 400
    assert response.json()["detail"] == (
        "Uploaded file is empty."
    )
