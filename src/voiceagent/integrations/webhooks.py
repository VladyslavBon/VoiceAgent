"""Outgoing webhooks (CRM-style): signed, retried, idempotent.

Signature (Stripe-style, replay-safe): header
    X-VoiceAgent-Signature: t=<unix ts>,v1=<hex HMAC-SHA256(secret, "<t>.<raw body>")>
Receivers recompute the HMAC over the raw body and reject old timestamps.
X-VoiceAgent-Event-Id is stable across retries, so receivers can deduplicate.
Retries: network errors, 429 and 5xx, with exponential backoff; 4xx is final.
"""

import asyncio
import hashlib
import hmac
import json
import time
import uuid
from dataclasses import dataclass
from typing import Any

import httpx

from voiceagent.core.logging import get_logger

log = get_logger("voiceagent.webhooks")


def sign(secret: str, timestamp: int, body: bytes) -> str:
    mac = hmac.new(secret.encode(), f"{timestamp}.".encode() + body, hashlib.sha256)
    return f"t={timestamp},v1={mac.hexdigest()}"


def verify(secret: str, header: str, body: bytes, *, tolerance_s: int = 300) -> bool:
    try:
        parts = dict(p.split("=", 1) for p in header.split(","))
        ts = int(parts["t"])
    except (ValueError, KeyError):
        return False
    if abs(time.time() - ts) > tolerance_s:
        return False
    return hmac.compare_digest(sign(secret, ts, body), header)


@dataclass(frozen=True)
class Delivery:
    event_id: str
    ok: bool
    attempts: int
    status: int | None


async def deliver(
    url: str,
    secret: str,
    event: str,
    data: dict[str, Any],
    *,
    client: httpx.AsyncClient | None = None,
    max_attempts: int = 4,
    base_delay_s: float = 0.5,
) -> Delivery:
    event_id = str(uuid.uuid4())
    body = json.dumps({"id": event_id, "type": event, "data": data}, default=str).encode()
    own = client is None
    client = client or httpx.AsyncClient(timeout=5)
    status: int | None = None
    try:
        for attempt in range(1, max_attempts + 1):
            ts = int(time.time())
            headers = {
                "Content-Type": "application/json",
                "X-VoiceAgent-Event-Id": event_id,
                "X-VoiceAgent-Signature": sign(secret, ts, body),
            }
            try:
                r = await client.post(url, content=body, headers=headers)
                status = r.status_code
                if r.is_success:
                    return Delivery(event_id, True, attempt, status)
                if status != 429 and status < 500:
                    break  # the receiver rejected it: retrying won't help
            except httpx.HTTPError as e:
                log.warning("webhook_error", attempt=attempt, error=type(e).__name__)
            if attempt < max_attempts:
                await asyncio.sleep(base_delay_s * 2 ** (attempt - 1))
        log.warning("webhook_failed", event_type=event, status=status, event_id=event_id)
        return Delivery(event_id, False, attempt, status)
    finally:
        if own:
            await client.aclose()
