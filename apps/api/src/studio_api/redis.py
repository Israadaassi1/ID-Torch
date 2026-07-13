"""Shared async Redis access.

Clients are cached per event loop: asyncio Redis connections are
loop-bound, and tests/Celery tasks each run their own loop. In the API
process there is one loop, so this is effectively a singleton pool.
"""

import asyncio
from asyncio import AbstractEventLoop
from weakref import WeakKeyDictionary

import redis.asyncio as aioredis

from studio_api.settings import get_settings

_clients: "WeakKeyDictionary[AbstractEventLoop, aioredis.Redis]" = WeakKeyDictionary()


def get_redis() -> aioredis.Redis:
    loop = asyncio.get_running_loop()
    client = _clients.get(loop)
    if client is None:
        client = aioredis.from_url(get_settings().redis_url, decode_responses=True)
        _clients[loop] = client
    return client
