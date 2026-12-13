"""One shared async Redis client per URL and timeout, for the caches."""

from functools import lru_cache

from redis.asyncio import Redis


@lru_cache(maxsize=4)
def shared_redis(redis_url: str, timeout_s: float) -> Redis:
    """Return the client, reading and connecting within timeout_s; values are text."""
    return Redis.from_url(
        redis_url, decode_responses=True, socket_timeout=timeout_s,
        socket_connect_timeout=timeout_s,
    )
