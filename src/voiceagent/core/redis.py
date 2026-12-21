"""Redis client factory (redis-py asyncio)."""

from redis.asyncio import Redis

from voiceagent.core.config import Settings


def create_redis(settings: Settings) -> Redis:
    return Redis.from_url(str(settings.redis_url), decode_responses=True)
