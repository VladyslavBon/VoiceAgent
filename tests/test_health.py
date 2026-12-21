import asyncio

from fastapi.testclient import TestClient
from pydantic import SecretStr

from voiceagent.api.app import create_app
from voiceagent.api.health import run_checks
from voiceagent.core.config import Settings


async def _ok() -> None:
    return None


async def _boom() -> None:
    raise ConnectionError("refused")


async def _slow() -> None:
    await asyncio.sleep(5)


async def test_run_checks_all_ok() -> None:
    report = await run_checks({"a": _ok, "b": _ok}, timeout_s=1)
    assert report.status == "ok"
    assert set(report.checks) == {"a", "b"}


async def test_run_checks_reports_error_and_timeout_without_raising() -> None:
    report = await run_checks({"ok": _ok, "err": _boom, "slow": _slow}, timeout_s=0.05)
    assert report.status == "error"
    assert report.checks["ok"].status == "ok"
    assert report.checks["err"].error == "ConnectionError: refused"
    assert report.checks["slow"].error == "timeout"


def _unreachable_settings() -> Settings:
    # _env_file=None: independent of a developer's .env; the dummy key only lets the app
    # build its embedder client, nothing is called.
    return Settings(
        _env_file=None,  # type: ignore[call-arg]
        env="test",
        openrouter_api_key=SecretStr("test"),
        database_url="postgresql+asyncpg://x:x@127.0.0.1:1/x",  # type: ignore[arg-type]
        redis_url="redis://127.0.0.1:1/0",  # type: ignore[arg-type]
        livekit_url="http://127.0.0.1:1",
        health_check_timeout_s=1.0,
    )


def test_live_and_ready_when_dependencies_down() -> None:
    with TestClient(create_app(_unreachable_settings())) as client:
        live = client.get("/health/live", headers={"x-request-id": "abc"})
        assert live.status_code == 200
        assert live.headers["x-request-id"] == "abc"

        ready = client.get("/health/ready")
        assert ready.status_code == 503
        body = ready.json()
        assert body["status"] == "error"
        assert {k for k, v in body["checks"].items() if v["status"] == "error"} == {
            "postgres",
            "redis",
            "livekit",
        }
