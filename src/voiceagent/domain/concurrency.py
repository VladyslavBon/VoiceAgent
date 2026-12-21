"""Per-tenant concurrent-call limit in Redis (one sorted set per tenant).

member = call id, score = expiry (unix seconds). Acquire is one Lua script, so two API
instances can't both take the last slot. Slots expire on their own: a crashed worker or a
caller who never connects can't leak capacity forever.

  API reserves a slot for a short TTL (agent must join) -> worker extends it to the max
  call duration when the call starts -> worker releases it when the call ends.
"""

import time
import uuid

from redis.asyncio import Redis

_ACQUIRE = """
redis.call('ZREMRANGEBYSCORE', KEYS[1], '-inf', ARGV[1])
if redis.call('ZSCORE', KEYS[1], ARGV[3]) then
  redis.call('ZADD', KEYS[1], ARGV[2], ARGV[3])
  return 1
end
if redis.call('ZCARD', KEYS[1]) < tonumber(ARGV[4]) then
  redis.call('ZADD', KEYS[1], ARGV[2], ARGV[3])
  redis.call('EXPIRE', KEYS[1], ARGV[5])
  return 1
end
return 0
"""


def _key(tenant_id: uuid.UUID) -> str:
    return f"calls:active:{tenant_id}"


async def acquire_slot(
    redis: Redis, tenant_id: uuid.UUID, call_id: uuid.UUID, *, limit: int, ttl_s: float
) -> bool:
    now = time.time()
    ok = await redis.eval(
        _ACQUIRE, 1, _key(tenant_id), now, now + ttl_s, str(call_id), limit, int(ttl_s) + 60
    )
    return bool(ok)


async def extend_slot(redis: Redis, tenant_id: uuid.UUID, call_id: uuid.UUID, ttl_s: float) -> None:
    await redis.zadd(_key(tenant_id), {str(call_id): time.time() + ttl_s}, xx=True)


async def release_slot(redis: Redis, tenant_id: uuid.UUID, call_id: uuid.UUID) -> None:
    await redis.zrem(_key(tenant_id), str(call_id))


async def active_calls(redis: Redis, tenant_id: uuid.UUID) -> int:
    key = _key(tenant_id)
    await redis.zremrangebyscore(key, "-inf", time.time())
    return int(await redis.zcard(key))


# Fixed-window counter: INCR and the first EXPIRE in one script, so a crash between them
# cannot leave a counter that never expires (which would lock a client out for good).
_RATE_LUA = """
local n = redis.call('INCR', KEYS[1])
if n == 1 then redis.call('EXPIRE', KEYS[1], ARGV[1]) end
return n
"""


async def within_rate_limit(redis: Redis, key: str, limit: int, window_s: int) -> bool:
    """Count one request for `key`; False once more than `limit` arrived in the window."""
    n = await redis.eval(_RATE_LUA, 1, f"ratelimit:{key}", window_s)
    return int(n) <= limit
