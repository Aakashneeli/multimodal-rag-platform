import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from threading import Thread

import pytest
from fastapi.testclient import TestClient

from multimodal_rag_backend.app import create_app
from multimodal_rag_backend.config import load_config


@pytest.fixture(autouse=True)
def _disable_local_qdrant_env(monkeypatch):
    monkeypatch.setenv("QDRANT_BASE_URL", "")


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
        if payload.get("stream"):
            chunks = [
                {
                    "model": payload["model"],
                    "response": "Based on the retrieved evidence, ",
                    "done": False,
                },
                {
                    "model": payload["model"],
                    "response": "The Pacific Ocean is the largest ocean on Earth.",
                    "done": True,
                },
            ]
            body = ("\n".join(json.dumps(chunk) for chunk in chunks) + "\n").encode(
                "utf-8"
            )
            self.send_response(200)
            self.send_header("Content-Type", "application/x-ndjson")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return

        body = json.dumps(
            {
                "response": "Based on the retrieved evidence, The Pacific Ocean is the largest ocean on Earth. [paragraph 1]"
            }
        ).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format, *args):
        return


def _fake_ollama_server() -> tuple[str, HTTPServer, type[BaseHTTPRequestHandler]]:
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
        body = json.dumps({"embedding": {"values": [0.5, 0.25, 0.125, 0.0625]}}).encode(
            "utf-8"
        )
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format, *args):
        return


def _fake_gemini_server() -> tuple[str, HTTPServer, type[BaseHTTPRequestHandler]]:
    class Handler(_GeminiEmbedHandler):
        pass

    Handler.requests = []
    server = HTTPServer(("127.0.0.1", 0), Handler)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return f"http://127.0.0.1:{server.server_port}", server, Handler


def test_phase2_routes_import_and_answer_from_grounded_document(tmp_path: Path, monkeypatch):
    app_data_root = tmp_path / "app-data"
    source_path = tmp_path / "ocean-notes.txt"
    source_path.write_text(
        "\n\n".join(
            [
                "The Pacific Ocean is the largest ocean on Earth.",
                "The Pacific covers more area than all landmasses combined.",
            ]
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("APP_DATA_ROOT", str(app_data_root))
    client = TestClient(create_app())

    import_response = client.post(
        "/assets/imports",
        json={"source_path": str(source_path)},
    )

    assert import_response.status_code == 201
    imported_asset = import_response.json()
    assert imported_asset["segment_count"] == 2
    assert imported_asset["managed_path"].startswith(str(app_data_root))
    assert imported_asset["ingestion"]["duration_ms"] >= 0
    assert imported_asset["ingestion"]["fast_ready_target_ms"] == 10000
    assert imported_asset["ingestion"]["within_fast_ready"] is True

    answer_response = client.post(
        "/chat/answers",
        json={
            "question": "Which ocean is the largest on Earth?",
            "asset_ids": [imported_asset["asset_id"]],
        },
    )

    assert answer_response.status_code == 200
    body = answer_response.json()
    assert "Pacific Ocean" in body["answer_text"]
    assert body["citations"]
    assert body["citations"][0]["asset_id"] == imported_asset["asset_id"]
    assert body["evidence_pack"]["items"][0]["citation_label"] == "paragraph 1"


def test_phase2_import_route_uses_qdrant_when_configured(tmp_path: Path, monkeypatch):
    qdrant_url, server, handler_class = _fake_qdrant_server()
    app_data_root = tmp_path / "app-data"
    source_path = tmp_path / "qdrant-route-notes.txt"
    source_path.write_text(
        "SQLite stores metadata.\n\nQdrant stores vectors.",
        encoding="utf-8",
    )
    monkeypatch.setenv("APP_DATA_ROOT", str(app_data_root))
    monkeypatch.setenv("QDRANT_BASE_URL", qdrant_url)

    try:
        client = TestClient(create_app())
        response = client.post("/assets/imports", json={"source_path": str(source_path)})
    finally:
        server.shutdown()

    assert response.status_code == 201
    assert load_config().qdrant_base_url == qdrant_url
    assert len(handler_class.upserts) == 1


def test_phase2_answer_route_uses_qdrant_for_retrieval_when_configured(
    tmp_path: Path, monkeypatch
):
    qdrant_url, server, handler_class = _fake_qdrant_server()
    app_data_root = tmp_path / "app-data"
    source_path = tmp_path / "qdrant-route-notes.txt"
    source_path.write_text(
        "The library stores canonical metadata in SQLite.\n\nVectors live in Qdrant.",
        encoding="utf-8",
    )
    monkeypatch.setenv("APP_DATA_ROOT", str(app_data_root))
    monkeypatch.setenv("QDRANT_BASE_URL", qdrant_url)
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://127.0.0.1:9")

    try:
        client = TestClient(create_app())
        import_response = client.post("/assets/imports", json={"source_path": str(source_path)})
        answer_response = client.post(
            "/chat/answers",
            json={"question": "Where does the library store canonical metadata?"},
        )
    finally:
        server.shutdown()

    assert import_response.status_code == 201
    assert answer_response.status_code == 200
    assert "SQLite" in answer_response.json()["text"]
    assert len(handler_class.queries) >= 1


def test_phase2_answer_route_uses_ollama_when_available(tmp_path: Path, monkeypatch):
    ollama_url, server, handler_class = _fake_ollama_server()
    app_data_root = tmp_path / "app-data"
    source_path = tmp_path / "ocean-notes.txt"
    source_path.write_text(
        "\n\n".join(
            [
                "The Pacific Ocean is the largest ocean on Earth.",
                "The Pacific covers more area than all landmasses combined.",
            ]
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("APP_DATA_ROOT", str(app_data_root))
    monkeypatch.setenv("OLLAMA_BASE_URL", ollama_url)
    monkeypatch.setenv("OLLAMA_MODEL", "gemma4:e4b")

    try:
        client = TestClient(create_app())
        import_response = client.post(
            "/assets/imports",
            json={"source_path": str(source_path)},
        )
        answer_response = client.post(
            "/chat/answers",
            json={
                "question": "Which ocean is the largest on Earth?",
                "asset_ids": [import_response.json()["asset_id"]],
            },
        )
    finally:
        server.shutdown()

    assert answer_response.status_code == 200
    assert "Pacific Ocean" in answer_response.json()["text"]
    assert len(handler_class.requests) == 1
    assert handler_class.requests[0]["model"] == "gemma4:e4b"


def test_phase2_streaming_answer_route_streams_text_and_final_citations(
    tmp_path: Path, monkeypatch
):
    ollama_url, server, handler_class = _fake_ollama_server()
    app_data_root = tmp_path / "app-data"
    source_path = tmp_path / "ocean-notes.txt"
    source_path.write_text(
        "\n\n".join(
            [
                "The Pacific Ocean is the largest ocean on Earth.",
                "The Pacific covers more area than all landmasses combined.",
            ]
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("APP_DATA_ROOT", str(app_data_root))
    monkeypatch.setenv("OLLAMA_BASE_URL", ollama_url)
    monkeypatch.setenv("OLLAMA_MODEL", "gemma4:e4b")

    try:
        client = TestClient(create_app())
        client.post("/assets/imports", json={"source_path": str(source_path)})
        with client.stream(
            "POST",
            "/chat/answers/stream",
            json={"question": "Which ocean is the largest on Earth?"},
        ) as response:
            lines = [
                json.loads(line)
                for line in response.iter_lines()
                if line
            ]
    finally:
        server.shutdown()

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("application/x-ndjson")
    assert "".join(
        line.get("delta", "") for line in lines if line["event"] == "token"
    ) == "Based on the retrieved evidence, The Pacific Ocean is the largest ocean on Earth."
    assert lines[-1]["event"] == "done"
    assert lines[-1]["grounded"] is True
    assert lines[-1]["citations"][0]["label"] == "ocean-notes.txt segment 1"
    assert handler_class.requests[-1]["stream"] is True


def test_phase2_routes_use_gemini_embeddings_when_configured(
    tmp_path: Path, monkeypatch
):
    gemini_url, server, handler_class = _fake_gemini_server()
    app_data_root = tmp_path / "app-data"
    source_path = tmp_path / "gemini-route-notes.txt"
    source_path.write_text(
        "Phase 2 proves grounded document chat.\n\nEvery grounded answer cites evidence.",
        encoding="utf-8",
    )
    monkeypatch.setenv("APP_DATA_ROOT", str(app_data_root))
    monkeypatch.setenv("GEMINI_API_KEY", "test-gemini-key")
    monkeypatch.setenv("GEMINI_BASE_URL", gemini_url)
    monkeypatch.setenv("GEMINI_EMBEDDING_MODEL", "gemini-embedding-2")
    monkeypatch.setenv("GEMINI_OUTPUT_DIMENSIONALITY", "4")
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://127.0.0.1:9")

    try:
        client = TestClient(create_app())
        import_response = client.post(
            "/assets/imports",
            json={"source_path": str(source_path)},
        )
        answer_response = client.post(
            "/chat/answers",
            json={"question": "What does Phase 2 prove?"},
        )
    finally:
        server.shutdown()

    assert import_response.status_code == 201
    assert answer_response.status_code == 200
    assert len(handler_class.requests) == 4
    assert "taskType" not in handler_class.requests[0]
    assert handler_class.requests[0]["outputDimensionality"] == 4
    assert handler_class.requests[0]["content"]["parts"][0]["text"].startswith(
        "title: none | text: "
    )
    assert handler_class.requests[2]["content"]["parts"][0]["text"] == (
        "task: question answering | query: What does Phase 2 prove?"
    )
    assert handler_class.requests[3]["content"]["parts"][0]["text"] == (
        "task: question answering | query: What does Phase 2 prove?"
    )
