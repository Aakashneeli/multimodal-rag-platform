from pathlib import Path

from fastapi.testclient import TestClient

from multimodal_rag_backend.app import create_app
from multimodal_rag_backend.grounded_documents import (
    ExtractiveAnswerGenerator,
    GroundedDocumentService,
    HashingEmbeddingProvider,
    InMemoryVectorIndex,
    SqliteDocumentLibrary,
)


def _build_service(tmp_path: Path) -> GroundedDocumentService:
    app_data_root = tmp_path / "app-data"
    return GroundedDocumentService(
        library=SqliteDocumentLibrary(app_data_root),
        embedding_provider=HashingEmbeddingProvider(),
        vector_index=InMemoryVectorIndex(),
        answer_generator=ExtractiveAnswerGenerator(),
    )


def test_phase2_routes_import_and_answer_a_grounded_question(tmp_path):
    source = tmp_path / "phase2-notes.txt"
    source.write_text(
        (
            "Phase 2 proves the first grounded text and document chat slice.\n\n"
            "Every grounded answer must cite the original source segment."
        ),
        encoding="utf-8",
    )
    client = TestClient(create_app(document_service=_build_service(tmp_path)))

    import_response = client.post("/assets/import", json={"source_path": str(source)})
    answer_response = client.post(
        "/chat/answers",
        json={"question": "What does Phase 2 prove?"},
    )

    assert import_response.status_code == 201
    assert import_response.json()["filename"] == "phase2-notes.txt"
    assert import_response.json()["segment_count"] == 2
    assert answer_response.status_code == 200
    assert answer_response.json()["grounded"] is True
    assert "first grounded text and document chat slice" in answer_response.json()["text"]
    assert answer_response.json()["citations"] == [
        {
            "label": "phase2-notes.txt segment 1",
            "asset_id": import_response.json()["asset_id"],
            "segment_id": answer_response.json()["citations"][0]["segment_id"],
            "snippet": "Phase 2 proves the first grounded text and document chat slice.",
        }
    ]
