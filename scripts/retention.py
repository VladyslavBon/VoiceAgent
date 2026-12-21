"""Apply the data retention policy (run daily, e.g. from cron).

uv run python scripts/retention.py
"""

import asyncio
import json

from voiceagent.core.config import get_settings
from voiceagent.db.session import create_engine, create_session_factory
from voiceagent.domain.retention import apply_retention


async def main() -> None:
    s = get_settings()
    engine = create_engine(s)
    async with create_session_factory(engine)() as db:
        result = await apply_retention(
            db,
            transcript_days=s.transcript_retention_days,
            contact_days=s.callback_contact_retention_days,
        )
    print(json.dumps(result))
    await engine.dispose()


if __name__ == "__main__":
    asyncio.run(main())
