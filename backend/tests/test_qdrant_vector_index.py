import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from threading import Thread

from multimodal_rag_backend.grounded_documents import (
    ExtractiveAnswerGenerator,
    GroundedDocumentService,
    HashingEmbeddingProvider,
    QdrantVectorIndex,
    SqliteDocumentLibrary,
)


class _QdrantHandler(BaseHTTPRequestHandler):
    upserts: list[dict[str, object]] = []
    queries: list[dict[str, object]] = []

    def do_PUT(self):
        if self.path != "/collections/document_segments/points":
            self.send_response(404)
            self.end_headers()
            return

        content_length = int(self.headers["Content-Length"])
        payload = json.loads(self.rfile.read(content_length))
        self.upserts.append(payload)
        body = json.dumps({"status": "ok"}).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        if self.path != "/collections/document_segments/points/query":
            self.send_response(404)
            self.end_headers()
            return

        content_length = int(self.headers["Content-Length"])
        payload = json.loads(self.rfile.read(content_length))
        self.queries.append(payload)
        points: list[dict[str, object]] = []
        if self.upserts:
            for index, point in enumerate(self.upserts[0]["points"]):
                points.append(
                    {
                        "id": point["id"],
                        "score": 1.0 - (index * 0.1),
                        "payload": point["payload"],
                    }
                )
        body = json.dumps({"status": "ok", "result": {"points": points}}).encode(
            "utf-8"
        )
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format, *args):
        return


def _fake_qdrant_server() -> tuple[str, HTTPServer, type[BaseHTTPRequestHandler]]:
    class Handler(_QdrantHandler):
        pass

    Handler.upserts = []
    Handler.queries = []
    server = HTTPServer(("127.0.0.1", 0), Handler)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return f"http://127.0.0.1:{server.server_port}", server, Handler


def test_import_document_upserts_segments_to_qdrant(tmp_path: Path):
    qdrant_url, server, handler_class = _fake_qdrant_server()
    source = tmp_path / "qdrant-notes.txt"
    source.write_text(
        "The library stores canonical metadata in SQLite.\n\nVectors live in Qdrant.",
        encoding="utf-8",
    )
    service = GroundedDocumentService(
        library=SqliteDocumentLibrary(tmp_path / "app-data"),
        embedding_provider=HashingEmbeddingProvider(),
        vector_index=QdrantVectorIndex(base_url=qdrant_url),
        answer_generator=ExtractiveAnswerGenerator(),
    )

    try:
        imported = service.import_document(source)
    finally:
        server.shutdown()

    assert imported.segment_count == 2
    assert len(handler_class.upserts) == 1
    points = handler_class.upserts[0]["points"]
    assert len(points) == 2
    assert points[0]["payload"]["asset_id"] == imported.asset_id
    assert points[0]["payload"]["filename"] == "qdrant-notes.txt"
    assert points[0]["payload"]["segment_index"] == 0
    assert points[0]["payload"]["text"] == "The library stores canonical metadata in SQLite."
    assert isinstance(points[0]["vector"], list)
    assert len(points[0]["vector"]) == 64


def test_service_can_retrieve_grounded_evidence_from_qdrant(tmp_path: Path):
    qdrant_url, server, handler_class = _fake_qdrant_server()
    source = tmp_path / "qdrant-notes.txt"
    source.write_text(
        "The library stores canonical metadata in SQLite.\n\nVectors live in Qdrant.",
        encoding="utf-8",
    )
    service = GroundedDocumentService(
        library=SqliteDocumentLibrary(tmp_path / "app-data"),
        embedding_provider=HashingEmbeddingProvider(),
        vector_index=QdrantVectorIndex(base_url=qdrant_url),
        answer_generator=ExtractiveAnswerGenerator(),
    )

    try:
        service.import_document(source)
        answer = service.answer_question("Where does the library store canonical metadata?")
    finally:
        server.shutdown()

    assert answer.grounded is True
    assert answer.text == "The library stores canonical metadata in SQLite."
    assert [citation.label for citation in answer.citations] == [
        "qdrant-notes.txt segment 1"
    ]
    assert len(handler_class.queries) == 1
    assert handler_class.queries[0]["limit"] == 3
    assert handler_class.queries[0]["with_payload"] is True
