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
from typing import Final

from litellm.constants import CACHE_ENTRY_EXPIRES_AT_KEY
from litellm.litellm_core_utils.core_helpers import as_str_mapping


def _ttl_seconds(ttl: object) -> float | None:
    if isinstance(ttl, bool) or not isinstance(ttl, (int, float, str)):
        return None
    try:
        seconds: Final = float(ttl)
    except (ValueError, OverflowError):
        return None
    return seconds if math.isfinite(seconds) and seconds > 0 else None


def with_cache_expiry(value: object, ttl: object) -> object:
    """Stamp when ``value`` expires, for stores that cannot expire an object themselves.

    The expiry is one extra field on the stored mapping, so readers that do not know it still read the entry.
    Values that are not mappings, and writes without a usable ``ttl``, are stored as they are.
    """
    seconds: Final = _ttl_seconds(ttl)
    fields: Final = as_str_mapping(value)
    if seconds is None or fields is None:
        return value
    return {**fields, CACHE_ENTRY_EXPIRES_AT_KEY: time.time() + seconds}


def cache_entry_has_expired(value: object) -> bool:
    fields: Final = as_str_mapping(value)
    if fields is None or CACHE_ENTRY_EXPIRES_AT_KEY not in fields:
        return False
    expires_at: Final = fields[CACHE_ENTRY_EXPIRES_AT_KEY]
    if isinstance(expires_at, bool) or not isinstance(expires_at, (int, float)):
        return True
    return time.time() >= expires_at


def unexpired_cache_value(value: object) -> object | None:
    """``value`` as it was written, or None once the expiry stamped by ``with_cache_expiry`` has passed.

    Entries written without a ``ttl`` carry no expiry and are always returned.
    """
    if cache_entry_has_expired(value):
        return None
    fields: Final = as_str_mapping(value)
    if fields is None or CACHE_ENTRY_EXPIRES_AT_KEY not in fields:
        return value
    return {name: field for name, field in fields.items() if name != CACHE_ENTRY_EXPIRES_AT_KEY}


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
