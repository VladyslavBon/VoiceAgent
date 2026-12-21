"""Field-level encryption for PII at rest (customer phone numbers).

Fernet (AES-128-CBC + HMAC-SHA256, random IV): the same phone encrypts to a different
ciphertext each time, so the column cannot be searched or joined by value. Nothing
in the app looks a customer up by phone; add a keyed hash column if that changes.

DATA_ENCRYPTION_KEY holds one or more keys, comma-separated: the first encrypts, every
key decrypts. To rotate, put the new key first, re-encrypt (MultiFernet.rotate), then
drop the old key.

What it protects against: a leaked database dump or backup, and anyone with read
access to the database but not to the app's environment. Not against a compromised app
server, which holds the key.
"""

from cryptography.fernet import Fernet, InvalidToken, MultiFernet
from pydantic import SecretStr

_cipher: MultiFernet | None = None


def configure(keys: SecretStr | None) -> None:
    global _cipher
    raw = [k.strip() for k in (keys.get_secret_value() if keys else "").split(",") if k.strip()]
    _cipher = MultiFernet([Fernet(k.encode()) for k in raw]) if raw else None


def _require() -> MultiFernet:
    if _cipher is None:
        raise RuntimeError(
            "DATA_ENCRYPTION_KEY is not set: phone numbers are stored encrypted "
            "(see .env.example for how to generate a key)"
        )
    return _cipher


def encrypt(value: str) -> str:
    return _require().encrypt(value.encode()).decode()


def decrypt(token: str) -> str:
    try:
        return _require().decrypt(token.encode()).decode()
    except InvalidToken as e:
        # Wrong or rotated-out key, or plaintext that skipped the migration: fail loudly
        # rather than hand back garbage or the ciphertext.
        raise RuntimeError("cannot decrypt a field: check DATA_ENCRYPTION_KEY") from e
