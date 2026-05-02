import json
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from multimodal_rag_backend.config import load_config
from multimodal_rag_backend.grounded_documents import (
    AssetImportRequest,
    ExtractiveAnswerGenerator,
    GeminiEmbeddingProvider,
    GroundedAnswerRequest,
    GroundedDocumentService,
    GroundedDocumentModule,
    HashingEmbeddingProvider,
    InMemoryVectorIndex,
    OllamaAnswerGenerator,
    QdrantVectorIndex,
    SqliteDocumentLibrary,
)
from multimodal_rag_backend.public_settings import build_public_settings
from multimodal_rag_backend.setup_status import build_setup_status


class AssetImportPayload(BaseModel):
    source_path: str
    display_name: str | None = None


class GroundedAnswerPayload(BaseModel):
    question: str
    top_k: int = 3
    asset_ids: list[str] = []
    evidence_limit: int | None = None


def _build_document_service() -> GroundedDocumentService | None:
    config = load_config()
    if config.app_data_root is None:
        return None

    vector_index = (
        QdrantVectorIndex(base_url=config.qdrant_base_url)
        if config.qdrant_base_url
        else InMemoryVectorIndex()
    )
    embedding_provider = (
        GeminiEmbeddingProvider(
            api_key=config.gemini_api_key,
            base_url=config.gemini_base_url,
            model=config.gemini_embedding_model,
            output_dimensionality=config.gemini_output_dimensionality,
            fallback_provider=HashingEmbeddingProvider(
                dimensions=config.gemini_output_dimensionality
            ),
        )
        if config.gemini_api_key
        else HashingEmbeddingProvider()
    )
    answer_generator = OllamaAnswerGenerator(
        base_url=config.ollama_base_url,
        model=config.ollama_model,
        fallback_generator=ExtractiveAnswerGenerator(),
        timeout=config.ollama_timeout_seconds,
    )

    return GroundedDocumentService(
        library=SqliteDocumentLibrary(config.app_data_root),
        embedding_provider=embedding_provider,
        vector_index=vector_index,
        answer_generator=answer_generator,
    )


def create_app(document_service: GroundedDocumentService | None = None) -> FastAPI:
    app = FastAPI(title="Multimodal RAG Backend")
    resolved_service = (
        document_service if document_service is not None else _build_document_service()
    )
    grounded_document_module = (
        GroundedDocumentModule.from_service(resolved_service)
        if resolved_service is not None
        else None
    )

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/setup/status")
    def setup_status() -> dict[str, object]:
        return build_setup_status()

    @app.get("/settings/public")
    def public_settings() -> dict[str, object]:
        return build_public_settings()

    @app.post("/assets/import", status_code=201)
    @app.post("/assets/imports", status_code=201)
    def import_asset(payload: AssetImportPayload) -> dict[str, object]:
        if grounded_document_module is None:
            raise HTTPException(
                status_code=503,
                detail="APP_DATA_ROOT must be configured before Phase 2 document import is available.",
            )

        imported_asset = grounded_document_module.import_asset(
            AssetImportRequest(
                source_path=Path(payload.source_path),
                display_name=payload.display_name,
            )
        )
        return {
            "asset_id": imported_asset.asset_id,
            "filename": imported_asset.display_name,
            "display_name": imported_asset.display_name,
            "managed_path": str(imported_asset.managed_path),
            "mime_type": imported_asset.mime_type,
            "segment_count": imported_asset.segment_count,
            "ingestion": imported_asset.ingestion,
        }

    @app.post("/search/evidence")
    def retrieve_evidence(payload: GroundedAnswerPayload) -> dict[str, object]:
        if resolved_service is None:
            raise HTTPException(
                status_code=503,
                detail="APP_DATA_ROOT must be configured before Phase 2 evidence search is available.",
            )

        evidence = resolved_service.retrieve_evidence(
            payload.question, top_k=payload.top_k
        )
        return {
            "question": evidence.question,
            "items": [
                {
                    "asset_id": item.asset_id,
                    "segment_id": item.segment_id,
                    "label": item.label,
                    "snippet": item.snippet,
                    "score": item.score,
                }
                for item in evidence.items
            ],
        }

    @app.post("/chat/answers")
    def answer_question(payload: GroundedAnswerPayload) -> dict[str, object]:
        if resolved_service is None or grounded_document_module is None:
            raise HTTPException(
                status_code=503,
                detail="APP_DATA_ROOT must be configured before Phase 2 grounded chat is available.",
            )

        legacy_answer = resolved_service.answer_question(
            payload.question, top_k=payload.top_k
        )
        module_answer = grounded_document_module.answer_question(
            GroundedAnswerRequest(
                question=payload.question,
                asset_ids=tuple(payload.asset_ids),
                evidence_limit=payload.evidence_limit or payload.top_k,
            )
        )
        return {
            "text": legacy_answer.text,
            "answer_text": module_answer.answer_text,
            "grounded": legacy_answer.grounded,
            "citations": [
                {
                    "asset_id": citation.asset_id,
                    "segment_id": citation.segment_id,
                    "label": citation.label,
                    "snippet": citation.snippet,
                }
                for citation in legacy_answer.citations
            ],
            "evidence_pack": {
                "question": module_answer.evidence_pack.question,
                "items": [
                    {
                        "asset_id": item.asset_id,
                        "segment_id": item.segment_id,
                        "citation_id": item.citation_id,
                        "citation_label": item.citation_label,
                        "content": item.content,
                        "score": item.score,
                    }
                    for item in module_answer.evidence_pack.items
                ],
            },
        }

    @app.post("/chat/answers/stream")
    def stream_answer_question(payload: GroundedAnswerPayload) -> StreamingResponse:
        if resolved_service is None:
            raise HTTPException(
                status_code=503,
                detail="APP_DATA_ROOT must be configured before Phase 2 grounded chat is available.",
            )

        def event_stream():
            for event in resolved_service.stream_answer_question(
                payload.question, top_k=payload.top_k
            ):
                yield json.dumps(
                    {
                        "event": event.event,
                        "delta": event.delta,
                        "grounded": event.grounded,
                        "citations": [
                            {
                                "asset_id": citation.asset_id,
                                "segment_id": citation.segment_id,
                                "label": citation.label,
                                "snippet": citation.snippet,
                            }
                            for citation in event.citations
                        ],
                    }
                ) + "\n"

        return StreamingResponse(event_stream(), media_type="application/x-ndjson")

    return app


app = create_app()
