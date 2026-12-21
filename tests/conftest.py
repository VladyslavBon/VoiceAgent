"""Test-wide settings. Environment variables win over .env in pydantic-settings, so
these override a developer's real values for the test run only."""

import os

ADMIN_TOKEN = "test-admin-token"
ADMIN = {"Authorization": f"Bearer {ADMIN_TOKEN}"}

os.environ["ADMIN_TOKEN"] = ADMIN_TOKEN
# Integration tests start many web calls from one TestClient address.
os.environ["WEB_CALLS_PER_IP_PER_HOUR"] = "100000"
