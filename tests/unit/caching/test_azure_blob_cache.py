import json
import time
from typing import Final
from unittest.mock import MagicMock, patch, AsyncMock

import pytest
from fastapi.testclient import TestClient


from litellm.caching.azure_blob_cache import AzureBlobCache


@pytest.fixture
def mock_azure_dependencies():
    """Mock all Azure dependencies to avoid requiring actual Azure credentials"""

    # Create mock container clients that will be assigned to the cache instance
    mock_container_client = MagicMock()
    mock_async_container_client = AsyncMock()

    # Mock credentials
    mock_credential = MagicMock()
    mock_async_credential = AsyncMock()

    # Create mock blob service clients that return the container clients
    mock_blob_service_client = MagicMock()
    mock_blob_service_client.get_container_client.return_value = mock_container_client

    mock_async_blob_service_client = AsyncMock()
    # For AsyncMock, we need to make get_container_client return the mock directly, not a coroutine
    mock_async_blob_service_client.get_container_client = MagicMock(return_value=mock_async_container_client)

    # Patch Azure dependencies at their source locations
    with (
        patch("azure.identity.DefaultAzureCredential", return_value=mock_credential),
        patch(
            "azure.identity.aio.DefaultAzureCredential",
            return_value=mock_async_credential,
        ),
        patch(
            "azure.storage.blob.BlobServiceClient",
            return_value=mock_blob_service_client,
        ),
        patch(
            "azure.storage.blob.aio.BlobServiceClient",
            return_value=mock_async_blob_service_client,
        ),
    ):
        yield {
            "container_client": mock_container_client,
            "async_container_client": mock_async_container_client,
            "blob_service_client": mock_blob_service_client,
            "async_blob_service_client": mock_async_blob_service_client,
            "credential": mock_credential,
            "async_credential": mock_async_credential,
        }


@pytest.mark.asyncio
async def test_blob_cache_async_get_cache(mock_azure_dependencies):
    """Test async_get_cache method with mocked Azure dependencies"""

    # Create cache instance (this will use the mocked dependencies)
    cache = AzureBlobCache("https://my-test-host", "test-container")

    # Mock the download_blob response
    mock_blob = AsyncMock()
    mock_blob.readall.return_value = b'{"test_key": "test_value"}'

    # Set up the mock for download_blob on the actual container client instance
    cache.async_container_client.download_blob.return_value = mock_blob

    # Test successful cache retrieval
    result = await cache.async_get_cache("test_key")

    # Verify the call was made correctly
    cache.async_container_client.download_blob.assert_called_once_with("test_key")
    mock_blob.readall.assert_called_once()

    # Check the result
    assert result == {"test_key": "test_value"}


@pytest.mark.asyncio
async def test_blob_cache_async_get_cache_not_found(mock_azure_dependencies):
    """Test async_get_cache method when blob is not found"""

    # Import the exception inside the test to avoid import issues
    from azure.core.exceptions import ResourceNotFoundError

    cache = AzureBlobCache("https://my-test-host", "test-container")

    # Mock ResourceNotFoundError
    cache.async_container_client.download_blob.side_effect = ResourceNotFoundError("Blob not found")

    # Test cache miss
    result = await cache.async_get_cache("nonexistent_key")

    # Verify the call was made and result is None
    cache.async_container_client.download_blob.assert_called_once_with("nonexistent_key")
    assert result is None


@pytest.mark.asyncio
async def test_blob_cache_async_set_cache(mock_azure_dependencies):
    """Test async_set_cache method with mocked Azure dependencies"""

    cache = AzureBlobCache("https://my-test-host", "test-container")

    test_value = {"key": "value", "number": 42}

    # Test setting cache
    await cache.async_set_cache("test_key", test_value)

    # Verify the call was made correctly
    cache.async_container_client.upload_blob.assert_called_once_with(
        "test_key", '{"key": "value", "number": 42}', overwrite=True
    )


def test_blob_cache_sync_get_cache(mock_azure_dependencies):
    """Test sync get_cache method with mocked Azure dependencies"""

    cache = AzureBlobCache("https://my-test-host", "test-container")

    # Mock the download_blob response
    mock_blob = MagicMock()
    mock_blob.readall.return_value = b'{"sync_key": "sync_value"}'

    cache.container_client.download_blob.return_value = mock_blob

    # Test successful cache retrieval
    result = cache.get_cache("sync_key")

    # Verify the call was made correctly
    cache.container_client.download_blob.assert_called_once_with("sync_key")
    mock_blob.readall.assert_called_once()

    # Check the result
    assert result == {"sync_key": "sync_value"}


def test_blob_cache_sync_set_cache(mock_azure_dependencies):
    """Test sync set_cache method with mocked Azure dependencies"""

    cache = AzureBlobCache("https://my-test-host", "test-container")

    test_value = {"sync_key": "sync_value", "number": 123}

    # Test setting cache
    cache.set_cache("sync_test_key", test_value)

    # Verify the call was made correctly
    cache.container_client.upload_blob.assert_called_once_with(
        "sync_test_key", '{"sync_key": "sync_value", "number": 123}'
    )


@pytest.mark.parametrize(
    ("stored_ttl", "new_ttl", "expected_response"),
    [(None, 5, "fresh"), (5, None, "fresh"), (None, None, "old"), (20, None, "old")],
)
def test_blob_cache_sync_replaces_only_responses_affected_by_scoped_ttl(
    mock_azure_dependencies: dict[str, MagicMock],
    monkeypatch: pytest.MonkeyPatch,
    stored_ttl: int | None,
    new_ttl: int | None,
    expected_response: str,
) -> None:
    from azure.core import MatchConditions
    from azure.core.exceptions import ResourceExistsError

    monkeypatch.setattr(time, "time", lambda: 110.0)
    cache: Final = AzureBlobCache("https://my-test-host", "test-container")
    blob: Final = MagicMock()
    blob.properties.etag = '"version-1"'
    old_response: Final = {"response": "old", "timestamp": 100, "response_cache_ttl": stored_ttl}
    new_response: Final = {"response": "fresh", "timestamp": 110, "response_cache_ttl": new_ttl}
    blob.readall.return_value = json.dumps(old_response).encode()
    cache.container_client.download_blob.return_value = blob

    def upload_blob(key: str, value: str, *, overwrite: bool = False, **conditions: object) -> None:
        if not overwrite:
            raise ResourceExistsError(key)
        if stored_ttl is not None and new_ttl is None:
            assert conditions == {"etag": '"version-1"', "match_condition": MatchConditions.IfNotModified}
        blob.readall.return_value = value.encode()

    cache.container_client.upload_blob.side_effect = upload_blob
    cache.set_cache("cache-key", new_response)

    assert cache.get_cache("cache-key") == (new_response if expected_response == "fresh" else old_response)


def test_blob_cache_sync_get_cache_not_found(mock_azure_dependencies):
    """Test sync get_cache method when blob is not found"""

    from azure.core.exceptions import ResourceNotFoundError

    cache = AzureBlobCache("https://my-test-host", "test-container")

    # Mock ResourceNotFoundError
    cache.container_client.download_blob.side_effect = ResourceNotFoundError("Blob not found")

    # Test cache miss
    result = cache.get_cache("nonexistent_key")

    # Verify the call was made and result is None
    cache.container_client.download_blob.assert_called_once_with("nonexistent_key")
    assert result is None


@pytest.mark.asyncio
async def test_blob_cache_async_set_cache_pipeline(mock_azure_dependencies):
    """Test async_set_cache_pipeline method with mocked Azure dependencies"""

    cache = AzureBlobCache("https://my-test-host", "test-container")

    # Test data for pipeline
    cache_list = [
        ("key1", {"value": "data1"}),
        ("key2", {"value": "data2"}),
        ("key3", {"value": "data3"}),
    ]

    # Test pipeline cache setting
    await cache.async_set_cache_pipeline(cache_list)

    # Verify all calls were made correctly
    expected_calls = [
        (("key1", '{"value": "data1"}'), {"overwrite": True}),
        (("key2", '{"value": "data2"}'), {"overwrite": True}),
        (("key3", '{"value": "data3"}'), {"overwrite": True}),
    ]

    assert cache.async_container_client.upload_blob.call_count == 3
    for expected_call in expected_calls:
        cache.async_container_client.upload_blob.assert_any_call(*expected_call[0], **expected_call[1])


class _Clock:
    def __init__(self, now: float) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> _Clock:
    current: Final = _Clock(1000.0)
    monkeypatch.setattr(time, "time", current)
    return current


@pytest.fixture
def blob_store(mock_azure_dependencies: dict[str, MagicMock]) -> dict[str, str]:
    """Back the mocked sync and async container clients with a dict so writes can be read back."""
    from azure.core.exceptions import ResourceExistsError, ResourceNotFoundError

    store: Final[dict[str, str]] = {}

    def upload_blob(key: str, value: str, *, overwrite: bool = False, **conditions: object) -> None:
        if key in store and not overwrite:
            raise ResourceExistsError(key)
        store[key] = value

    def download_blob(key: str) -> MagicMock:
        if key not in store:
            raise ResourceNotFoundError(key)
        blob: Final = MagicMock()
        blob.readall.return_value = store[key].encode()
        blob.properties.etag = f'"{hash(store[key])}"'
        return blob

    async def async_upload_blob(key: str, value: str, *, overwrite: bool = False, **conditions: object) -> None:
        upload_blob(key, value, overwrite=overwrite, **conditions)

    async def async_download_blob(key: str) -> AsyncMock:
        if key not in store:
            raise ResourceNotFoundError(key)
        blob: Final = AsyncMock()
        blob.readall.return_value = store[key].encode()
        return blob

    mock_azure_dependencies["container_client"].upload_blob.side_effect = upload_blob
    mock_azure_dependencies["container_client"].download_blob.side_effect = download_blob
    mock_azure_dependencies["async_container_client"].upload_blob.side_effect = async_upload_blob
    mock_azure_dependencies["async_container_client"].download_blob.side_effect = async_download_blob
    return store


def test_blob_cache_sync_entry_expires_after_ttl_and_is_replaced(blob_store: dict[str, str], clock: _Clock) -> None:
    cache: Final = AzureBlobCache("https://my-test-host", "test-container")
    cache.set_cache("key", {"response": "old"}, ttl=10)

    clock.now = 1009.0
    assert cache.get_cache("key") == {"response": "old"}

    clock.now = 1010.0
    assert cache.get_cache("key") is None

    cache.set_cache("key", {"response": "new"}, ttl=10)
    assert cache.get_cache("key") == {"response": "new"}
    clock.now = 1019.0
    assert cache.get_cache("key") == {"response": "new"}


def test_blob_cache_sync_write_without_ttl_replaces_expired_entry(blob_store: dict[str, str], clock: _Clock) -> None:
    cache: Final = AzureBlobCache("https://my-test-host", "test-container")
    cache.set_cache("key", {"response": "old"}, ttl=10)

    cache.set_cache("key", {"response": "ignored"})
    assert cache.get_cache("key") == {"response": "old"}

    clock.now = 1010.0
    cache.set_cache("key", {"response": "new"})
    assert cache.get_cache("key") == {"response": "new"}


@pytest.mark.asyncio
async def test_blob_cache_async_entry_expires_after_ttl_and_is_replaced(
    blob_store: dict[str, str], clock: _Clock
) -> None:
    cache: Final = AzureBlobCache("https://my-test-host", "test-container")
    await cache.async_set_cache("key", {"response": "old"}, ttl=10)

    clock.now = 1009.0
    assert await cache.async_get_cache("key") == {"response": "old"}

    clock.now = 1010.0
    assert await cache.async_get_cache("key") is None

    await cache.async_set_cache("key", {"response": "new"}, ttl=10)
    assert await cache.async_get_cache("key") == {"response": "new"}


@pytest.mark.asyncio
async def test_blob_cache_pipeline_entries_expire_after_ttl(blob_store: dict[str, str], clock: _Clock) -> None:
    cache: Final = AzureBlobCache("https://my-test-host", "test-container")
    await cache.async_set_cache_pipeline([("a", {"embedding": [1]}), ("b", {"embedding": [2]})], ttl=5)

    assert await cache.async_get_cache("a") == {"embedding": [1]}
    assert cache.get_cache("b") == {"embedding": [2]}

    clock.now = 1005.0
    assert await cache.async_get_cache("a") is None
    assert cache.get_cache("b") is None


@pytest.mark.asyncio
async def test_blob_cache_entries_without_ttl_never_expire(blob_store: dict[str, str], clock: _Clock) -> None:
    cache: Final = AzureBlobCache("https://my-test-host", "test-container")
    cache.set_cache("written", {"response": "kept"})
    blob_store["legacy"] = '{"timestamp": 1.0, "response": "legacy"}'

    clock.now = 10_000_000.0
    assert cache.get_cache("written") == {"response": "kept"}
    assert await cache.async_get_cache("written") == {"response": "kept"}
    assert cache.get_cache("legacy") == {"timestamp": 1.0, "response": "legacy"}
    assert await cache.async_get_cache("legacy") == {"timestamp": 1.0, "response": "legacy"}


@pytest.mark.asyncio
@pytest.mark.parametrize("ttl_source", ["cache", "request"])
@pytest.mark.parametrize("sync", [True, False])
async def test_blob_response_cache_follows_ttl(
    blob_store: dict[str, str], clock: _Clock, ttl_source: str, sync: bool
) -> None:
    from litellm.caching import Cache

    cache: Final = Cache(
        type="azure-blob",
        azure_account_url="https://my-test-host",
        azure_blob_container="test-container",
        ttl=10 if ttl_source == "cache" else None,
    )
    request: Final = {
        "model": "gpt-4o",
        "messages": [{"role": "user", "content": "hi"}],
        **({"cache": {"ttl": 10}} if ttl_source == "request" else {}),
    }

    async def add(response: str) -> None:
        if sync:
            cache.add_cache({"id": response}, **request)
        else:
            await cache.async_add_cache({"id": response}, **request)

    async def get() -> object:
        return cache.get_cache(**request) if sync else await cache.async_get_cache(**request)

    await add("old")
    clock.now = 1009.0
    assert await get() == {"id": "old"}

    clock.now = 1010.0
    assert await get() is None

    await add("new")
    clock.now = 1015.0
    assert await get() == {"id": "new"}


@pytest.mark.asyncio
async def test_blob_embedding_cache_list_input_follows_ttl(blob_store: dict[str, str], clock: _Clock) -> None:
    from litellm.caching import Cache
    from litellm.types.utils import EmbeddingResponse

    cache: Final = Cache(
        type="azure-blob", azure_account_url="https://my-test-host", azure_blob_container="test-container", ttl=10
    )
    inputs: Final = ["first", "second"]
    result: Final = EmbeddingResponse(
        model="text-embedding-3-small",
        data=[
            {"object": "embedding", "index": 0, "embedding": [0.1]},
            {"object": "embedding", "index": 1, "embedding": [0.2]},
        ],
    )
    await cache.async_add_cache_pipeline(result, model="text-embedding-3-small", input=inputs)
    assert len(blob_store) == 2

    clock.now = 1009.0
    assert all(cache.get_cache(model="text-embedding-3-small", input=text) is not None for text in inputs)
    async_hits: Final = [await cache.async_get_cache(model="text-embedding-3-small", input=text) for text in inputs]
    assert all(hit is not None for hit in async_hits)

    clock.now = 1010.0
    assert [cache.get_cache(model="text-embedding-3-small", input=text) for text in inputs] == [None, None]
    assert [await cache.async_get_cache(model="text-embedding-3-small", input=text) for text in inputs] == [None, None]
