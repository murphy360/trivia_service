import pytest
from httpx import ASGITransport, AsyncClient
from pydantic import ValidationError

from app.core.config import Settings
from app.main import app


async def _client() -> AsyncClient:
    return AsyncClient(transport=ASGITransport(app=app), base_url="http://test")


async def test_wrong_key_of_the_right_length_is_refused():
    async with await _client() as client:
        response = await client.get("/questions", headers={"X-API-Key": "test-kez"})
    assert response.status_code == 401


async def test_right_key_is_accepted():
    async with await _client() as client:
        response = await client.get("/questions", headers={"X-API-Key": "test-key"})
    assert response.status_code == 200


async def test_health_needs_no_key():
    async with await _client() as client:
        response = await client.get("/health")
    assert response.status_code == 200


@pytest.mark.parametrize("key", ["", "   ", "change-me"])
def test_a_key_nobody_chose_fails_settings(key):
    with pytest.raises(ValidationError, match="TRIVIA_SERVICE_API_KEY"):
        Settings(TRIVIA_SERVICE_API_KEY=key)
