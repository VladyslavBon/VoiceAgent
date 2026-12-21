"""API access control.

One admin bearer token (ADMIN_TOKEN) for everything that reads or changes tenant data,
transcripts or spends money on demand. The public surface is health, the call page and
POST /web-calls, which has its own per-IP rate limit and the tenant's daily budget.

A single shared token fits one operator; per-tenant keys with scopes are the next step
for real multi-tenant use (see docs/threat-model.md).
"""

import hmac

from fastapi import HTTPException, Request
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from voiceagent.core.config import Settings

_bearer = HTTPBearer(auto_error=False)


async def require_admin(request: Request) -> None:
    settings: Settings = request.app.state.settings
    if settings.admin_token is None or not settings.admin_token.get_secret_value():
        # Fail closed: a deployment that forgot the token must not serve transcripts.
        raise HTTPException(503, "admin API is disabled: set ADMIN_TOKEN")
    creds: HTTPAuthorizationCredentials | None = await _bearer(request)
    expected = settings.admin_token.get_secret_value().encode()
    # Constant-time comparison: no timing side channel on the token.
    if creds is None or not hmac.compare_digest(creds.credentials.encode(), expected):
        raise HTTPException(401, "invalid or missing admin token", {"WWW-Authenticate": "Bearer"})
