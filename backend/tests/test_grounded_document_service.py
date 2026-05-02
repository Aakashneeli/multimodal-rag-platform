import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
import sqlite3
from threading import Thread
import zlib

from multimodal_rag_backend.grounded_documents import (
    ExtractiveAnswerGenerator,
    GeminiEmbeddingProvider,
    GroundedDocumentService,
    HashingEmbeddingProvider,
    InMemoryVectorIndex,
    OllamaAnswerGenerator,
    SqliteDocumentLibrary,
)


class _OllamaGenerateHandler(BaseHTTPRequestHandler):
    requests: list[dict[str, object]] = []

    def do_POST(self):
        if self.path != "/api/generate":
            self.send_response(404)
            self.end_headers()
            return

        content_length = int(self.headers["Content-Length"])
        payload = json.loads(self.rfile.read(content_length))
        self.requests.append(payload)
        response_body = json.dumps(
            {
                "response": "Phase 2 proves the first grounded text and document chat slice. [phase2-notes.txt segment 1]"
            }
        ).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(response_body)))
        self.end_headers()
        self.wfile.write(response_body)

    def log_message(self, format, *args):
        return


def _fake_ollama_generate_server() -> tuple[str, HTTPServer, type[BaseHTTPRequestHandler]]:
    class Handler(_OllamaGenerateHandler):
        pass

    Handler.requests = []
    server = HTTPServer(("127.0.0.1", 0), Handler)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return f"http://127.0.0.1:{server.server_port}", server, Handler


class _GeminiEmbedHandler(BaseHTTPRequestHandler):
    requests: list[dict[str, object]] = []

    def do_POST(self):
        if self.path != "/v1beta/models/gemini-embedding-2:embedContent":
            self.send_response(404)
            self.end_headers()
            return

        content_length = int(self.headers["Content-Length"])
        payload = json.loads(self.rfile.read(content_length))
        self.requests.append(payload)
        embedding = {
            "embedding": {
                "values": [0.5, 0.25, 0.125, 0.0625]
            }
        }
        response_body = json.dumps(embedding).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(response_body)))
        self.end_headers()
        self.wfile.write(response_body)

    def log_message(self, format, *args):
        return


def _fake_gemini_embed_server() -> tuple[str, HTTPServer, type[BaseHTTPRequestHandler]]:
    class Handler(_GeminiEmbedHandler):
        pass

    Handler.requests = []
    server = HTTPServer(("127.0.0.1", 0), Handler)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return f"http://127.0.0.1:{server.server_port}", server, Handler


def _build_service(tmp_path: Path) -> GroundedDocumentService:
    app_data_root = tmp_path / "app-data"
    return GroundedDocumentService(
        library=SqliteDocumentLibrary(app_data_root),
        embedding_provider=HashingEmbeddingProvider(),
        vector_index=InMemoryVectorIndex(),
        answer_generator=ExtractiveAnswerGenerator(),
    )


def test_imported_document_can_answer_a_grounded_question(tmp_path):
    source = tmp_path / "phase2-notes.txt"
    source.write_text(
        (
            "Phase 2 proves the first grounded text and document chat slice.\n\n"
            "Every grounded answer must cite the original source segment."
        ),
        encoding="utf-8",
    )
    service = _build_service(tmp_path)

    imported = service.import_document(source)
    answer = service.answer_question("What does Phase 2 prove?")

    assert imported.filename == "phase2-notes.txt"
    assert imported.segment_count == 2
    assert imported.managed_path.exists()
    assert imported.managed_path.read_text(encoding="utf-8") == source.read_text(
        encoding="utf-8"
    )
    assert answer.grounded is True
    assert "first grounded text and document chat slice" in answer.text
    assert [citation.label for citation in answer.citations] == [
        "phase2-notes.txt segment 1"
    ]


def test_service_refuses_to_answer_when_retrieved_evidence_is_weak(tmp_path):
    source = tmp_path / "phase2-notes.txt"
    source.write_text(
        "Phase 2 proves the first grounded text and document chat slice.",
        encoding="utf-8",
    )
    service = _build_service(tmp_path)
    service.import_document(source)

    answer = service.answer_question("What GPU does the system require for video OCR?")

    assert answer.grounded is False
    assert answer.citations == ()
    assert answer.text == "I can't answer from the retrieved library evidence."


def test_service_can_use_ollama_to_generate_a_grounded_answer(tmp_path):
    ollama_url, server, handler_class = _fake_ollama_generate_server()
    source = tmp_path / "phase2-notes.txt"
    source.write_text(
        (
            "Phase 2 proves the first grounded text and document chat slice.\n\n"
            "Every grounded answer must cite the original source segment."
        ),
        encoding="utf-8",
    )
    service = GroundedDocumentService(
        library=SqliteDocumentLibrary(tmp_path / "app-data"),
        embedding_provider=HashingEmbeddingProvider(),
        vector_index=InMemoryVectorIndex(),
        answer_generator=OllamaAnswerGenerator(
            base_url=ollama_url,
            model="gemma4:e4b",
            fallback_generator=ExtractiveAnswerGenerator(),
        ),
    )

    try:
        service.import_document(source)
        answer = service.answer_question("What does Phase 2 prove?")
    finally:
        server.shutdown()

    assert answer.grounded is True
    assert "first grounded text and document chat slice" in answer.text
    assert len(handler_class.requests) == 1
    assert handler_class.requests[0]["model"] == "gemma4:e4b"
    assert "Question: What does Phase 2 prove?" in handler_class.requests[0]["prompt"]
    assert "phase2-notes.txt segment 1" in handler_class.requests[0]["prompt"]


def test_service_can_import_and_query_a_pdf_document(tmp_path):
    source = Path(__file__).parent / "seed_data" / "phase2-grounding-seed.pdf"
    service = _build_service(tmp_path)

    imported = service.import_document(source)
    answer = service.answer_question("What does every grounded answer cite?")

    assert imported.filename == "phase2-grounding-seed.pdf"
    assert imported.segment_count == 2
    assert answer.grounded is True
    assert "Every grounded answer cites evidence." in answer.text
    assert [citation.label for citation in answer.citations] == [
        "phase2-grounding-seed.pdf segment 2"
    ]


def test_service_can_use_gemini_embeddings_for_documents_and_queries(tmp_path):
    gemini_url, server, handler_class = _fake_gemini_embed_server()
    source = tmp_path / "phase2-notes.txt"
    source.write_text(
        (
            "Phase 2 proves the first grounded text and document chat slice.\n\n"
            "Every grounded answer must cite the original source segment."
        ),
        encoding="utf-8",
    )
    service = GroundedDocumentService(
        library=SqliteDocumentLibrary(tmp_path / "app-data"),
        embedding_provider=GeminiEmbeddingProvider(
            api_key="test-gemini-key",
            base_url=gemini_url,
            model="gemini-embedding-2",
            output_dimensionality=4,
            fallback_provider=HashingEmbeddingProvider(dimensions=4),
        ),
        vector_index=InMemoryVectorIndex(),
        answer_generator=ExtractiveAnswerGenerator(),
    )

    try:
        service.import_document(source)
        answer = service.answer_question("What does Phase 2 prove?")
    finally:
        server.shutdown()

    assert answer.grounded is True
    assert "first grounded text and document chat slice" in answer.text
    assert len(handler_class.requests) == 3
    assert "taskType" not in handler_class.requests[0]
    assert handler_class.requests[0]["outputDimensionality"] == 4
    assert handler_class.requests[0]["content"]["parts"][0]["text"].startswith(
        "title: none | text: "
    )
    assert "taskType" not in handler_class.requests[2]
    assert handler_class.requests[2]["content"]["parts"][0]["text"] == (
        "task: question answering | query: What does Phase 2 prove?"
    )


def test_service_can_import_a_compressed_pdf_with_tj_text_arrays(tmp_path):
    source = tmp_path / "compressed-grounding.pdf"
    pdf_stream = (
        "BT\n"
        "/F1 12 Tf\n"
        "72 100 Td\n"
        "[(Phase 2 proves ) (grounded document chat.)] TJ\n"
        "0 -18 Td\n"
        "[(Every grounded answer ) (cites evidence.)] TJ\n"
        "ET\n"
    ).encode("utf-8")
    compressed_stream = zlib.compress(pdf_stream)
    source.write_bytes(
        (
            b"%PDF-1.4\n"
            b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n"
            b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n"
            b"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 300 144] "
            b"/Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>\nendobj\n"
            + f"4 0 obj\n<< /Length {len(compressed_stream)} /Filter /FlateDecode >>\nstream\n".encode(
                "utf-8"
            )
            + compressed_stream
            + b"\nendstream\nendobj\n"
            b"5 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n"
            b"trailer\n<< /Root 1 0 R >>\n%%EOF\n"
        )
    )
    service = _build_service(tmp_path)

    imported = service.import_document(source)
    answer = service.answer_question("What does every grounded answer cite?")

    assert imported.segment_count == 2
    assert answer.grounded is True
    assert answer.text == "Every grounded answer cites evidence."


def test_import_document_records_ingestion_timing_metrics(tmp_path):
    source = tmp_path / "timed-phase2-notes.txt"
    source.write_text(
        "Phase 2 proves the first grounded text and document chat slice.",
        encoding="utf-8",
    )
    service = _build_service(tmp_path)

    imported = service.import_document(source)

    assert imported.ingestion is not None
    assert imported.ingestion["duration_ms"] >= 0
    assert imported.ingestion["fast_ready_target_ms"] == 10000
    assert imported.ingestion["within_fast_ready"] is True

    database_path = tmp_path / "app-data" / "library.db"
    with sqlite3.connect(database_path) as connection:
        row = connection.execute(
            """
            select duration_ms, fast_ready_target_ms, within_fast_ready
            from ingestion_runs
            where asset_id = ?
            """,
            (imported.asset_id,),
        ).fetchone()

    assert row is not None
    assert row[0] >= 0
    assert row[1] == 10000
    assert row[2] == 1


def test_service_can_extract_text_from_real_world_pdf_fixture(tmp_path):
    source = Path(__file__).parent / "seed_data" / "test.pdf"
    service = _build_service(tmp_path)

    imported = service.import_document(source)
    evidence = service.retrieve_evidence(
        "What methodology does this technical note summarise?", top_k=2
    )

    assert imported.segment_count >= 1
    assert evidence.items
    assert "technical note summarises the methodology" in evidence.items[0].snippet.lower()
