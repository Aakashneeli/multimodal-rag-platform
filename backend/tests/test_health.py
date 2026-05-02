from fastapi.testclient import TestClient

from multimodal_rag_backend.app import create_app


def test_health_reports_backend_liveness():
    response = TestClient(create_app()).get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}
