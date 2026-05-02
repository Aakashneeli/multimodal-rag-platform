import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from threading import Thread

from fastapi.testclient import TestClient

from multimodal_rag_backend.app import create_app


class _OllamaTagsHandler(BaseHTTPRequestHandler):
    models: list[dict[str, str]] = []

    def do_GET(self):
        if self.path != "/api/tags":
            self.send_response(404)
            self.end_headers()
            return

        payload = json.dumps({"models": self.models}).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, format, *args):
        return


def _fake_ollama_base_url(models):
    class Handler(_OllamaTagsHandler):
        pass

    Handler.models = models
    server = HTTPServer(("127.0.0.1", 0), Handler)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return f"http://127.0.0.1:{server.server_port}", server


def test_setup_status_reports_configured_app_data_root(tmp_path, monkeypatch):
    monkeypatch.setenv("APP_DATA_ROOT", str(tmp_path))

    response = TestClient(create_app()).get("/setup/status")

    assert response.status_code == 200
    body = response.json()
    assert body["app_data_root"] == {
        "status": "ok",
        "path": str(tmp_path),
        "message": "App data root is configured and writable.",
        "guidance": None,
    }


def test_setup_status_reports_missing_gemini_key_without_exposing_secret(
    tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("APP_DATA_ROOT", str(tmp_path))
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    response = TestClient(create_app()).get("/setup/status")

    assert response.status_code == 200
    body = response.json()
    assert body["providers"]["gemini"] == {
        "status": "missing",
        "configured": False,
        "message": "Gemini API key is not configured.",
        "guidance": "Set GEMINI_API_KEY in the backend environment. Do not expose it through frontend environment variables.",
    }


def test_setup_status_reports_configured_gemini_key_without_exposing_value(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("APP_DATA_ROOT", str(tmp_path))
    monkeypatch.setenv("GEMINI_API_KEY", "super-secret-gemini-key")

    response = TestClient(create_app()).get("/setup/status")

    assert response.status_code == 200
    body = response.json()
    assert body["providers"]["gemini"] == {
        "status": "ok",
        "configured": True,
        "message": "Gemini credential is configured.",
        "guidance": None,
    }
    assert "super-secret-gemini-key" not in str(body)


def test_setup_status_reports_ollama_unavailable_with_guidance(tmp_path, monkeypatch):
    monkeypatch.setenv("APP_DATA_ROOT", str(tmp_path))
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://127.0.0.1:9")
    monkeypatch.setenv("OLLAMA_MODEL", "gemma4:e4b")

    response = TestClient(create_app()).get("/setup/status")

    assert response.status_code == 200
    body = response.json()
    assert body["ollama"]["service"] == {
        "status": "unavailable",
        "base_url": "http://127.0.0.1:9",
        "message": "Ollama service is not reachable.",
        "guidance": "Start Ollama and confirm the backend can reach OLLAMA_BASE_URL.",
    }
    assert body["ollama"]["model"] == {
        "status": "unknown",
        "name": "gemma4:e4b",
        "message": "Model availability cannot be checked until Ollama is reachable.",
        "guidance": "After Ollama is running, pull the configured model with: ollama pull gemma4:e4b",
    }


def test_setup_status_reports_missing_ollama_model_separately_from_service(
    tmp_path, monkeypatch
):
    base_url, server = _fake_ollama_base_url(models=[{"name": "llama3.2:latest"}])
    monkeypatch.setenv("APP_DATA_ROOT", str(tmp_path))
    monkeypatch.setenv("OLLAMA_BASE_URL", base_url)
    monkeypatch.setenv("OLLAMA_MODEL", "gemma4:e4b")

    try:
        response = TestClient(create_app()).get("/setup/status")
    finally:
        server.shutdown()

    assert response.status_code == 200
    body = response.json()
    assert body["ollama"]["service"]["status"] == "ok"
    assert body["ollama"]["model"] == {
        "status": "missing",
        "name": "gemma4:e4b",
        "message": "Configured Ollama model is not installed.",
        "guidance": "Pull the configured model with: ollama pull gemma4:e4b",
    }


def test_setup_status_reports_missing_local_binaries_with_guidance(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("APP_DATA_ROOT", str(tmp_path))
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://127.0.0.1:9")
    monkeypatch.setenv("PATH", "")

    response = TestClient(create_app()).get("/setup/status")

    assert response.status_code == 200
    body = response.json()
    assert body["local_dependencies"]["ffmpeg"] == {
        "status": "missing",
        "command": "ffmpeg",
        "message": "ffmpeg is not available on PATH.",
        "guidance": "Install FFmpeg and ensure the ffmpeg command is available to the backend process.",
    }
    assert body["local_dependencies"]["ocr"] == {
        "status": "missing",
        "command": "tesseract",
        "message": "OCR engine is not available on PATH.",
        "guidance": "Install Tesseract OCR and ensure the tesseract command is available to the backend process.",
    }
