"""
Base Cache implementation. All cache implementations should inherit from this class.

Has 4 methods:
    - set_cache
    - get_cache
    - async_set_cache
    - async_get_cache
"""

import json
import math
import time
from abc import ABC, abstractmethod
from collections.abc import Mapping
from typing import Final

from litellm.litellm_core_utils.core_helpers import as_str_mapping


def response_cache_entry_is_fresh(entry: object, max_age: float | None = None) -> bool:
    fields: Final = as_str_mapping(entry)
    if fields is None or "timestamp" not in fields:
        return True
    timestamp: Final = fields["timestamp"]
    if not isinstance(timestamp, (int, float)):
        return False
    age: Final = time.time() - timestamp
    stored_ttl: Final = fields.get("response_cache_ttl")
    if isinstance(stored_ttl, int) and age >= stored_ttl:
        return False
    return not (max_age is not None and age > max_age)


STORED_ENTRY_EXPIRES_AT_KEY: Final = "litellm_cache_expires_at"
STORED_ENTRY_VALUE_KEY: Final = "litellm_cache_value"


def _ttl_seconds(ttl: object) -> float | None:
    if isinstance(ttl, bool) or not isinstance(ttl, (int, float, str)):
        return None
    try:
        seconds: Final = float(ttl)
    except ValueError:
        return None
    return seconds if math.isfinite(seconds) else None


def entry_with_expiry(value: object, ttl: object) -> object:
    """Wrap `value` with its expiry time, for object stores (GCS, Azure Blob) without a native per-object TTL."""
    seconds: Final = _ttl_seconds(ttl)
    if seconds is None:
        return value
    return {STORED_ENTRY_EXPIRES_AT_KEY: time.time() + seconds, STORED_ENTRY_VALUE_KEY: value}


def _expiring_entry(stored: object) -> Mapping[str, object] | None:
    fields: Final = as_str_mapping(stored)
    if fields is None or STORED_ENTRY_EXPIRES_AT_KEY not in fields or STORED_ENTRY_VALUE_KEY not in fields:
        return None
    return fields


def stored_entry_expired(stored: object) -> bool:
    fields: Final = _expiring_entry(stored)
    if fields is None:
        return False
    expires_at: Final = fields[STORED_ENTRY_EXPIRES_AT_KEY]
    return isinstance(expires_at, bool) or not isinstance(expires_at, (int, float)) or time.time() >= expires_at


def unexpired_entry_value(stored: object) -> object | None:
    """Unwrap a value written by `entry_with_expiry`, or None once it expired. Other values are returned as stored."""
    fields: Final = _expiring_entry(stored)
    if fields is None:
        return stored
    return None if stored_entry_expired(fields) else fields[STORED_ENTRY_VALUE_KEY]


def semantic_cache_entry_text(value: object) -> str:
    if isinstance(value, str):
        return value
    try:
        return json.dumps(value)
    except (TypeError, ValueError):
        return str(value)


class BaseCache(ABC):
    def __init__(self, default_ttl: int = 60):
        self.default_ttl = default_ttl

    def get_ttl(self, **kwargs) -> int | None:
        kwargs_ttl: Final[int | None] = kwargs.get("ttl")
        if kwargs_ttl is not None:
            try:
                return int(kwargs_ttl)
            except ValueError:
                return self.default_ttl
        return self.default_ttl

    def set_cache(self, key, value: object, **kwargs) -> None:
        raise NotImplementedError

    async def async_set_cache(self, key, value: object, **kwargs) -> object:
        raise NotImplementedError

    @abstractmethod
    async def async_set_cache_pipeline(self, cache_list: list[tuple[str, object]], **kwargs: object) -> None:
        pass

    def get_cache(self, key, **kwargs: object) -> object:
        raise NotImplementedError

    async def async_get_cache(self, key, **kwargs) -> object:
        raise NotImplementedError

    async def batch_cache_write(self, key, value: object, **kwargs: object) -> None:
        raise NotImplementedError

    async def disconnect(self) -> None:
        raise NotImplementedError

    async def test_connection(self) -> dict[str, str]:
        """
        Test the cache connection.

        Returns:
            dict: {"status": "success" | "failed", "message": str, "error": Optional[str]}
        """
        raise NotImplementedError
