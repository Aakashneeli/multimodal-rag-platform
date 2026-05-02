import httpx


def check_ollama(base_url: str, model_name: str) -> dict[str, object]:
    try:
        response = httpx.get(f"{base_url.rstrip('/')}/api/tags", timeout=1.0)
        response.raise_for_status()
    except httpx.HTTPError:
        return {
            "service": {
                "status": "unavailable",
                "base_url": base_url,
                "message": "Ollama service is not reachable.",
                "guidance": "Start Ollama and confirm the backend can reach OLLAMA_BASE_URL.",
            },
            "model": {
                "status": "unknown",
                "name": model_name,
                "message": "Model availability cannot be checked until Ollama is reachable.",
                "guidance": f"After Ollama is running, pull the configured model with: ollama pull {model_name}",
            },
        }

    models = response.json().get("models", [])
    available_names = {model.get("name") for model in models}

    if model_name in available_names:
        model_status = {
            "status": "ok",
            "name": model_name,
            "message": "Configured Ollama model is available.",
            "guidance": None,
        }
    else:
        model_status = {
            "status": "missing",
            "name": model_name,
            "message": "Configured Ollama model is not installed.",
            "guidance": f"Pull the configured model with: ollama pull {model_name}",
        }

    return {
        "service": {
            "status": "ok",
            "base_url": base_url,
            "message": "Ollama service is reachable.",
            "guidance": None,
        },
        "model": model_status,
    }
