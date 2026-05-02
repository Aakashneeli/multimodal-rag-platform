from fastapi.testclient import TestClient

from multimodal_rag_backend.app import create_app


def test_public_settings_include_only_browser_safe_configuration(tmp_path, monkeypatch):
    monkeypatch.setenv("APP_DATA_ROOT", str(tmp_path))
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://ollama.local:11434")
    monkeypatch.setenv("OLLAMA_MODEL", "gemma4:e4b")
    monkeypatch.setenv("GEMINI_API_KEY", "super-secret-gemini-key")
    monkeypatch.setenv("GROQ_API_KEY", "super-secret-groq-key")
    monkeypatch.setenv("GROQ_MODEL", "qwen/qwen3-32b")
    monkeypatch.setenv("GROQ_FALLBACK_ENABLED", "true")

    response = TestClient(create_app()).get("/settings/public")

    assert response.status_code == 200
    body = response.json()
    assert body == {
        "app_data_root": str(tmp_path),
        "ollama_base_url": "http://ollama.local:11434",
        "ollama_model": "gemma4:e4b",
        "providers": {
            "gemini": {"configured": True},
            "groq": {
                "configured": True,
                "model": "qwen/qwen3-32b",
                "fallback_enabled": True,
            },
        },
    }
    assert "super-secret-gemini-key" not in str(body)
    assert "super-secret-groq-key" not in str(body)
