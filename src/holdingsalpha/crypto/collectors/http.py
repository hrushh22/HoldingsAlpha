"""Small HTTP helper with retries for public market data endpoints."""

from __future__ import annotations

import time
from typing import Any

import httpx

USER_AGENT = "holdingsalpha-collector/0.1 (+https://github.com/hrushh22/HoldingsAlpha)"


def request_json(
    client: httpx.Client,
    method: str,
    url: str,
    *,
    params: dict[str, Any] | None = None,
    json_body: Any = None,
    retries: int = 3,
    backoff: float = 1.5,
) -> Any:
    """Return the decoded JSON body, retrying on network errors, 429 and 5xx."""
    last_error: Exception | None = None
    for attempt in range(retries):
        try:
            response = client.request(method, url, params=params, json=json_body)
            if response.status_code == 429 or response.status_code >= 500:
                raise httpx.HTTPStatusError(
                    f"retryable status {response.status_code}", request=response.request, response=response
                )
            response.raise_for_status()
            return response.json()
        except (httpx.TransportError, httpx.HTTPStatusError) as exc:
            last_error = exc
            status = exc.response.status_code if isinstance(exc, httpx.HTTPStatusError) else None
            if status is not None and status < 500 and status != 429:
                break
            time.sleep(backoff * (attempt + 1))
    assert last_error is not None
    raise last_error


def make_client(timeout: float = 20.0) -> httpx.Client:
    return httpx.Client(timeout=timeout, headers={"User-Agent": USER_AGENT})


def now_ms() -> int:
    return time.time_ns() // 1_000_000
