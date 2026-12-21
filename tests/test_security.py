"""Access control, response headers and field encryption (no services needed)."""

import pytest
from cryptography.fernet import Fernet
from fastapi.testclient import TestClient
from pydantic import SecretStr

from tests.test_health import _unreachable_settings
from voiceagent.api.app import create_app
from voiceagent.core import crypto


def _client(token: str | None = "s3cret") -> TestClient:
    s = _unreachable_settings()
    s.admin_token = SecretStr(token) if token is not None else None
    return TestClient(create_app(s))


@pytest.mark.parametrize("path", ["/calls", "/stats/cost", "/tenants/demo-salon/kb"])
def test_admin_endpoints_need_the_token(path: str) -> None:
    with _client() as c:
        assert c.get(path).status_code == 401
        assert c.get(path, headers={"Authorization": "Bearer wrong"}).status_code == 401
        assert c.post("/moderation", json={"text": "hi"}).status_code == 401


def test_admin_api_fails_closed_without_a_configured_token() -> None:
    with _client(token=None) as c:
        assert c.get("/calls", headers={"Authorization": "Bearer anything"}).status_code == 503


def test_public_surface_and_security_headers() -> None:
    with _client() as c:
        live = c.get("/health/live")
        assert live.status_code == 200
        assert live.headers["x-content-type-options"] == "nosniff"
        assert live.headers["x-frame-options"] == "DENY"
        for page in ["/", "/admin"]:
            csp = c.get(page).headers["content-security-policy"]
            assert "script-src 'self' https://cdn.jsdelivr.net" in csp
            assert "unsafe-inline" not in csp.split("script-src")[1].split(";")[0]
        assert c.get("/static/admin.js").status_code == 200


def test_field_encryption_roundtrip_and_rotation() -> None:
    old, new = Fernet.generate_key().decode(), Fernet.generate_key().decode()
    crypto.configure(SecretStr(old))
    token = crypto.encrypt("+380971234567")
    assert "380971234567" not in token
    assert crypto.encrypt("+380971234567") != token  # random IV: no equality leaks
    crypto.configure(SecretStr(f"{new},{old}"))  # rotation: new key first, old still reads
    assert crypto.decrypt(token) == "+380971234567"
    crypto.configure(SecretStr(new))  # old key dropped
    with pytest.raises(RuntimeError, match="DATA_ENCRYPTION_KEY"):
        crypto.decrypt(token)
    crypto.configure(None)
    with pytest.raises(RuntimeError, match="not set"):
        crypto.encrypt("x")
