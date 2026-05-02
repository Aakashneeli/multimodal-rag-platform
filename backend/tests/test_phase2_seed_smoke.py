from pathlib import Path

from multimodal_rag_backend.grounded_documents import (
    ExtractiveAnswerGenerator,
    GroundedDocumentService,
    HashingEmbeddingProvider,
    InMemoryVectorIndex,
    SqliteDocumentLibrary,
)


def test_phase2_seed_document_supports_grounded_smoke_flow(tmp_path):
    seed_path = Path(__file__).parent / "seed_data" / "phase2-grounding-seed.txt"
    service = GroundedDocumentService(
        library=SqliteDocumentLibrary(tmp_path / "app-data"),
        embedding_provider=HashingEmbeddingProvider(),
        vector_index=InMemoryVectorIndex(),
        answer_generator=ExtractiveAnswerGenerator(),
    )

    imported = service.import_document(seed_path)
    answer = service.answer_question("What must every grounded answer cite?")

    assert imported.segment_count == 3
    assert answer.grounded is True
    assert answer.text == "Every grounded answer must cite the exact source segment it relies on."
    assert [citation.label for citation in answer.citations] == [
        "phase2-grounding-seed.txt segment 3"
    ]
