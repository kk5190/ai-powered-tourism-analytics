from fastapi.testclient import TestClient
from src.api.main import app
import pytest

client = TestClient(app)

def test_health_check():
    response = client.get("/")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "version": "1.0.0"}

# Note: We cannot easily test classify/recommend endpoints without trained models loaded.
# In a real CI environment, we would mock the model loading or ensure artifacts exist.
