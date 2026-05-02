from multimodal_rag_backend.config import load_config


def build_public_settings() -> dict[str, object]:
    config = load_config()

    return {
        "app_data_root": str(config.app_data_root) if config.app_data_root else None,
        "ollama_base_url": config.ollama_base_url,
        "ollama_model": config.ollama_model,
        "providers": {
            "gemini": {"configured": bool(config.gemini_api_key)},
            "groq": {
                "configured": bool(config.groq_api_key),
                "model": config.groq_model,
                "fallback_enabled": config.groq_fallback_enabled,
            },
        },
    }
