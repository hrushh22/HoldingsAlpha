"""Shared download plumbing: rate limiter, retries and an on-disk cache."""

from __future__ import annotations

import hashlib
import threading
import time
import zipfile
from collections.abc import Callable
from pathlib import Path

import httpx

RETRY_STATUS = frozenset({429, 500, 502, 503, 504})


class RateLimiter:
    """Spaces calls at least 1/rate seconds apart. Safe to share between threads."""

    def __init__(
        self,
        rate: float,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if rate <= 0:
            raise ValueError("rate must be positive")
        self._interval = 1.0 / rate
        self._clock = clock
        self._sleep = sleep
        self._next = 0.0
        self._lock = threading.Lock()

    def wait(self) -> None:
        """Block until the caller may send the next request."""
        with self._lock:
            now = self._clock()
            start = max(now, self._next)
            self._next = start + self._interval
        if start > now:
            self._sleep(start - now)


class Fetcher:
    """HTTP GET with a user agent, rate limit, retries with backoff and a local cache."""

    def __init__(
        self,
        user_agent: str,
        cache_dir: Path,
        limiter: RateLimiter | None = None,
        retries: int = 4,
        backoff: float = 1.0,
        timeout: float = 60.0,
        transport: httpx.BaseTransport | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._limiter = limiter
        self._retries = retries
        self._backoff = backoff
        self._sleep = sleep
        self._client = httpx.Client(
            headers={"User-Agent": user_agent},
            timeout=timeout,
            transport=transport,
            follow_redirects=True,
        )

    def close(self) -> None:
        self._client.close()

    def _cache_path(self, url: str, name: str | None) -> Path:
        if name is not None:
            return self.cache_dir / name
        digest = hashlib.sha256(url.encode()).hexdigest()[:16]
        return self.cache_dir / f"{digest}_{url.rstrip('/').rsplit('/', 1)[-1].split('?')[0]}"

    def _wait_before_retry(self, attempt: int, response: httpx.Response | None) -> None:
        delay = self._backoff * 2**attempt
        if response is not None:
            retry_after = response.headers.get("Retry-After")
            if retry_after is not None and retry_after.isdigit():
                delay = max(delay, float(retry_after))
        self._sleep(delay)

    def get(self, url: str) -> httpx.Response:
        """GET with rate limiting and retries on transport errors, 429 and 5xx."""
        last: Exception | None = None
        for attempt in range(self._retries + 1):
            if self._limiter is not None:
                self._limiter.wait()
            response: httpx.Response | None = None
            try:
                response = self._client.get(url)
                if response.status_code not in RETRY_STATUS:
                    response.raise_for_status()
                    return response
                last = httpx.HTTPStatusError(
                    f"status {response.status_code}", request=response.request, response=response
                )
            except httpx.TransportError as exc:
                last = exc
            if attempt < self._retries:
                self._wait_before_retry(attempt, response)
        assert last is not None
        raise last

    def get_bytes(self, url: str, name: str | None = None, use_cache: bool = True) -> bytes:
        """Fetch a small resource, reading and writing the cache when enabled."""
        path = self._cache_path(url, name)
        if use_cache and path.exists():
            return path.read_bytes()
        data = self.get(url).content
        if use_cache:
            _atomic_write(path, data)
        return data

    def download(self, url: str, name: str | None = None, expect_zip: bool = False) -> Path:
        """Stream a file into the cache and return its path. An existing file is reused."""
        path = self._cache_path(url, name)
        if path.exists():
            return path
        tmp = path.with_suffix(path.suffix + ".part")
        for attempt in range(self._retries + 1):
            if self._limiter is not None:
                self._limiter.wait()
            try:
                with self._client.stream("GET", url) as response:
                    if response.status_code in RETRY_STATUS and attempt < self._retries:
                        self._wait_before_retry(attempt, response)
                        continue
                    response.raise_for_status()
                    with tmp.open("wb") as fh:
                        for chunk in response.iter_bytes(1 << 20):
                            fh.write(chunk)
                break
            except httpx.TransportError:
                if attempt >= self._retries:
                    raise
                self._wait_before_retry(attempt, None)
        if expect_zip and not zipfile.is_zipfile(tmp):
            tmp.unlink(missing_ok=True)
            raise ValueError(f"{url} did not return a zip file")
        tmp.replace(path)
        return path


def _atomic_write(path: Path, data: bytes) -> None:
    tmp = path.with_suffix(path.suffix + ".part")
    tmp.write_bytes(data)
    tmp.replace(path)


def sha256_file(path: Path) -> str:
    """Hex SHA-256 of a file, read in chunks."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()
