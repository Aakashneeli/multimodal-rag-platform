from pathlib import Path

from multimodal_rag_backend.config import load_config
from multimodal_rag_backend.local_dependencies import check_local_dependencies
from multimodal_rag_backend.ollama import check_ollama


def _app_data_root_status(path: Path | None) -> dict[str, str | None]:
    if path is None:
        return {
            "status": "missing",
            "path": None,
            "message": "App data root is not configured.",
            "guidance": "Set APP_DATA_ROOT to a writable local directory for imported assets, derived files, logs, and databases.",
        }

    path.mkdir(parents=True, exist_ok=True)
    probe = path / ".write-test"
    probe.write_text("ok", encoding="utf-8")
    probe.unlink()

    return {
        "status": "ok",
        "path": str(path),
        "message": "App data root is configured and writable.",
        "guidance": None,
    }


def _credential_status(name: str, value: str | None) -> dict[str, str | bool | None]:
    configured = bool(value)
    if configured:
        return {
            "status": "ok",
            "configured": True,
            "message": f"{name} credential is configured.",
            "guidance": None,
        }

    return {
        "status": "missing",
        "configured": False,
        "message": f"{name} API key is not configured.",
        "guidance": f"Set {name.upper()}_API_KEY in the backend environment. Do not expose it through frontend environment variables.",
    }


def build_setup_status() -> dict[str, object]:
    config = load_config()

    return {
        "app_data_root": _app_data_root_status(config.app_data_root),
        "ollama": check_ollama(config.ollama_base_url, config.ollama_model),
        "local_dependencies": check_local_dependencies(),
        "providers": {
            "gemini": _credential_status("Gemini", config.gemini_api_key),
        },
    }
