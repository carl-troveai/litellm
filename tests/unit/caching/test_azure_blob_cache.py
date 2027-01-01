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
    mock_async_blob_service_client.get_container_client = MagicMock(
        return_value=mock_async_container_client
    )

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
    cache.async_container_client.download_blob.side_effect = ResourceNotFoundError(
        "Blob not found"
    )

    # Test cache miss
    result = await cache.async_get_cache("nonexistent_key")

    # Verify the call was made and result is None
    cache.async_container_client.download_blob.assert_called_once_with(
        "nonexistent_key"
    )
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
    cache.container_client.download_blob.side_effect = ResourceNotFoundError(
        "Blob not found"
    )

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
        cache.async_container_client.upload_blob.assert_any_call(
            *expected_call[0], **expected_call[1]
        )


class _Clock:
    """Moves the clock the cache expiry reads without touching the rest of the process."""

    def __init__(self) -> None:
        self._real = time.time
        self.offset = 0.0

    def time(self) -> float:
        return self._real() + self.offset


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> _Clock:
    from importlib import import_module

    fake: Final = _Clock()
    monkeypatch.setattr(import_module("litellm.caching.base_cache"), "time", fake)
    return fake


@pytest.fixture
def blob_container(mock_azure_dependencies: dict[str, MagicMock]) -> dict[str, str]:
    """An in-memory container behind both clients that keeps Azure's overwrite and etag rules."""
    from azure.core import MatchConditions
    from azure.core.exceptions import ResourceExistsError, ResourceModifiedError, ResourceNotFoundError

    store: Final[dict[str, str]] = {}
    versions: Final[dict[str, int]] = {}

    def upload_blob(
        key: str,
        value: str,
        overwrite: bool = False,
        etag: str | None = None,
        match_condition: MatchConditions | None = None,
    ) -> None:
        if key in store and not overwrite:
            raise ResourceExistsError(key)
        if match_condition == MatchConditions.IfNotModified and etag != str(versions.get(key)):
            raise ResourceModifiedError(key)
        store[key] = value
        versions[key] = versions.get(key, 0) + 1

    def download_blob(key: str) -> MagicMock:
        if key not in store:
            raise ResourceNotFoundError(key)
        blob: Final = MagicMock()
        blob.readall.return_value = store[key].encode()
        blob.properties.etag = str(versions.get(key))
        return blob

    async def async_download_blob(key: str) -> AsyncMock:
        blob: Final = AsyncMock()
        blob.readall.return_value = download_blob(key).readall.return_value
        return blob

    container: Final = mock_azure_dependencies["container_client"]
    container.upload_blob.side_effect = upload_blob
    container.download_blob.side_effect = download_blob
    async_container: Final = mock_azure_dependencies["async_container_client"]
    async_container.upload_blob.side_effect = upload_blob
    async_container.download_blob.side_effect = async_download_blob
    return store


@pytest.mark.asyncio
@pytest.mark.parametrize("sync", [True, False])
async def test_blob_cache_stops_serving_entry_after_ttl(
    blob_container: dict[str, str], clock: _Clock, sync: bool
) -> None:
    cache: Final = AzureBlobCache("https://my-test-host", "test-container")
    entry: Final = {"timestamp": 1.0, "response": "old"}

    async def write(value: dict[str, object], **kwargs: object) -> None:
        if sync:
            cache.set_cache("key", value, **kwargs)
        else:
            await cache.async_set_cache("key", value, **kwargs)

    async def read() -> object:
        return cache.get_cache("key") if sync else await cache.async_get_cache("key")

    await write(entry, ttl=10)
    # older readers see the entry's own fields where they were, plus one expiry field they ignore
    stored: Final = json.loads(blob_container["key"])
    assert {k: v for k, v in stored.items() if k != "litellm_cache_expires_at"} == entry

    clock.offset = 9
    assert await read() == entry
    clock.offset = 10
    assert await read() is None

    replacement: Final = {"timestamp": 2.0, "response": "new"}
    await write(replacement, ttl=10)
    assert await read() == replacement


def test_blob_cache_sync_write_without_ttl_replaces_expired_entry(
    blob_container: dict[str, str], clock: _Clock
) -> None:
    cache: Final = AzureBlobCache("https://my-test-host", "test-container")
    cache.set_cache("key", {"timestamp": 1.0, "response": "old"}, ttl=10)
    cache.set_cache("key", {"timestamp": 2.0, "response": "still old"})
    assert cache.get_cache("key") == {"timestamp": 1.0, "response": "old"}

    clock.offset = 10
    cache.set_cache("key", {"timestamp": 3.0, "response": "new"})
    assert cache.get_cache("key") == {"timestamp": 3.0, "response": "new"}


@pytest.mark.asyncio
@pytest.mark.parametrize("sync", [True, False])
async def test_blob_cache_serves_entries_without_ttl(
    blob_container: dict[str, str], clock: _Clock, sync: bool
) -> None:
    cache: Final = AzureBlobCache("https://my-test-host", "test-container")
    entry: Final = {"timestamp": 1.0, "response": "kept"}
    blob_container["stored-before-upgrade"] = json.dumps(entry)
    if sync:
        cache.set_cache("written-without-ttl", entry)
    else:
        await cache.async_set_cache("written-without-ttl", entry)
    assert json.loads(blob_container["written-without-ttl"]) == entry

    clock.offset = 10**9
    for key in ("stored-before-upgrade", "written-without-ttl"):
        assert (cache.get_cache(key) if sync else await cache.async_get_cache(key)) == entry


async def _wait_for_write(store: dict[str, str], answer: str) -> None:
    """Cache writes can run in the background; wait until the answer just served is in the container."""
    import asyncio

    deadline: Final = asyncio.get_event_loop().time() + 10
    while asyncio.get_event_loop().time() < deadline:
        if any(answer in value for value in store.values()):
            return
        await asyncio.sleep(0.01)


@pytest.mark.asyncio
@pytest.mark.parametrize("sync", [True, False])
@pytest.mark.parametrize("ttl_on", ["cache", "request"])
async def test_blob_response_cache_calls_model_again_after_ttl(
    blob_container: dict[str, str], clock: _Clock, sync: bool, ttl_on: str
) -> None:
    import litellm
    from litellm.caching import Cache

    litellm.cache = Cache(
        type="azure-blob",
        azure_account_url="https://my-test-host",
        azure_blob_container="test-container",
        ttl=10 if ttl_on == "cache" else None,
    )
    request: Final = {
        "model": "gpt-3.5-turbo",
        "messages": [{"role": "user", "content": f"azure blob ttl {sync} {ttl_on}"}],
        "caching": True,
        **({"cache": {"ttl": 10}} if ttl_on == "request" else {}),
    }

    async def ask(answer: str) -> str:
        response: Final = (
            litellm.completion(**request, mock_response=answer)
            if sync
            else await litellm.acompletion(**request, mock_response=answer)
        )
        content: Final = response.choices[0].message.content
        await _wait_for_write(blob_container, content)
        return content

    try:
        assert await ask("first") == "first"
        assert await ask("second") == "first"
        clock.offset = 11
        assert await ask("third") == "third"
        assert await ask("fourth") == "third"
    finally:
        litellm.cache = None
        litellm.success_callback = []
        litellm._async_success_callback = []


@pytest.mark.asyncio
async def test_blob_embedding_cache_replaces_expired_list_inputs(
    blob_container: dict[str, str], clock: _Clock
) -> None:
    from litellm.caching import Cache
    from litellm.types.utils import Embedding, EmbeddingResponse

    cache: Final = Cache(
        type="azure-blob", azure_account_url="https://my-test-host", azure_blob_container="test-container", ttl=10
    )
    inputs: Final = ["alpha", "beta"]

    def response(scale: float) -> EmbeddingResponse:
        return EmbeddingResponse(
            model="text-embedding-ada-002",
            data=[Embedding(embedding=[scale * (i + 1)], index=i, object="embedding") for i in range(len(inputs))],
        )

    async def cached_embeddings() -> list[object]:
        results: Final = [await cache.async_get_cache(model="text-embedding-ada-002", input=item) for item in inputs]
        return [None if result is None else result["embedding"] for result in results]

    await cache.async_add_cache_pipeline(response(1.0), model="text-embedding-ada-002", input=inputs)
    assert await cached_embeddings() == [[1.0], [2.0]]

    clock.offset = 11
    assert await cached_embeddings() == [None, None]

    await cache.async_add_cache_pipeline(response(10.0), model="text-embedding-ada-002", input=inputs)
    assert await cached_embeddings() == [[10.0], [20.0]]
