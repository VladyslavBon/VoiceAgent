"""Add the locally generated secrets the app needs to .env, if they are missing:
ADMIN_TOKEN (admin API and page) and DATA_ENCRYPTION_KEY (phone numbers at rest).
Values are written to .env only, never printed. Existing values are kept: replacing
DATA_ENCRYPTION_KEY would make stored phone numbers unreadable."""

import secrets
from pathlib import Path

from cryptography.fernet import Fernet

ENV = Path(__file__).resolve().parent.parent / ".env"


def main() -> None:
    text = ENV.read_text("utf-8") if ENV.exists() else ""
    present = {ln.split("=", 1)[0].strip() for ln in text.splitlines() if "=" in ln}
    # An empty value (KEY=) counts as missing.
    filled = {
        ln.split("=", 1)[0].strip()
        for ln in text.splitlines()
        if "=" in ln and ln.split("=", 1)[1].strip()
    }
    new = {
        "ADMIN_TOKEN": secrets.token_urlsafe(32),
        "DATA_ENCRYPTION_KEY": Fernet.generate_key().decode(),
    }
    lines = text.splitlines()
    added = []
    for key, value in new.items():
        if key in filled:
            continue
        if key in present:
            lines = [f"{key}={value}" if ln.split("=", 1)[0].strip() == key else ln for ln in lines]
        else:
            lines.append(f"{key}={value}")
        added.append(key)
    ENV.write_text("\n".join(lines) + "\n", "utf-8")
    print(f"added to .env: {', '.join(added)}" if added else ".env already has both secrets")


if __name__ == "__main__":
    main()
