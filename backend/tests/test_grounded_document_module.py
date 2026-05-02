from pathlib import Path

from multimodal_rag_backend.grounded_documents import (
    AssetImportRequest,
    GroundedAnswerRequest,
    GroundedDocumentModule,
)


def test_grounded_document_module_imports_retrieves_and_answers(tmp_path: Path):
    app_data_root = tmp_path / "app-data"
    source_path = tmp_path / "moon-notes.txt"
    source_path.write_text(
        "\n\n".join(
            [
                "The moon landing happened in 1969.",
                "Apollo 11 was the first crewed mission to land on the Moon.",
                "Neil Armstrong and Buzz Aldrin walked on the lunar surface.",
            ]
        ),
        encoding="utf-8",
    )
    module = GroundedDocumentModule(app_data_root=app_data_root)

    imported_asset = module.import_asset(AssetImportRequest(source_path=source_path))
    answer = module.answer_question(
        GroundedAnswerRequest(
            question="Which mission first landed humans on the Moon?",
            asset_ids=(imported_asset.asset_id,),
        )
    )

    assert imported_asset.mime_type == "text/plain"
    assert imported_asset.segment_count == 3
    assert imported_asset.managed_path.exists()
    assert imported_asset.managed_path.read_text(encoding="utf-8") == source_path.read_text(
        encoding="utf-8"
    )
    assert answer.answer_text.startswith("Based on the retrieved evidence")
    assert answer.citations
    assert answer.citations[0].asset_id == imported_asset.asset_id
    assert "Apollo 11" in answer.answer_text
    assert answer.evidence_pack.items[0].citation_label == "paragraph 2"
