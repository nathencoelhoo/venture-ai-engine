"""Polite async HTTP for the signal radar.

* **Per-host rate limiting**: a minimum interval between request starts for each host, enforced
  across all concurrent tasks (arXiv asks for roughly one request every three seconds; SEC EDGAR
  publishes a hard request-rate ceiling).
* **Per-host concurrency caps**: arXiv's terms require a single connection at a time.
* **Retries** with exponential backoff and jitter for transport errors, 429 and 5xx responses.
* **Server-directed waits**: ``Retry-After`` (seconds or HTTP date) and GitHub's
  ``X-RateLimit-Remaining`` / ``X-RateLimit-Reset`` are honoured. A wait longer than
  ``max_rate_limit_wait`` raises :class:`RateLimitedError` instead of silently sleeping for
  minutes or hours.
* **Host-scoped credentials**: auth headers are attached only to the host they were configured
  for, so a GitHub token can never be sent to another site.

The clock, sleep function, wall clock and random source are injectable, which makes every timing
behaviour deterministic under test. A custom ``httpx`` transport can be injected the same way.
"""

import asyncio
import random
import time
from collections.abc import Awaitable, Callable, Mapping
from contextlib import AbstractAsyncContextManager, nullcontext
from dataclasses import dataclass
from email.utils import parsedate_to_datetime
from types import TracebackType
from typing import Any, Self
from urllib.parse import urlsplit

import httpx

Sleep = Callable[[float], Awaitable[None]]
Clock = Callable[[], float]
Params = Mapping[str, str | int | float | list[str]]


class HttpError(RuntimeError):
    """Base class for radar HTTP failures."""


class NotFoundError(HttpError):
    """The server answered 404."""


class HttpStatusError(HttpError):
    """A non-retryable error status (for example 401, 403 without rate-limit hints, 422)."""

    def __init__(self, url: str, status_code: int, detail: str = "") -> None:
        message = f"HTTP {status_code} from {url}"
        super().__init__(f"{message}: {detail}" if detail else message)
        self.url = url
        self.status_code = status_code
        self.detail = detail


class RateLimitedError(HttpError):
    """The server asked us to wait longer than we are willing to."""


class RetriesExhaustedError(HttpError):
    """Every attempt failed with a retryable error."""


@dataclass(frozen=True, slots=True)
class RetryPolicy:
    max_attempts: int = 5
    base_delay: float = 1.0
    max_delay: float = 60.0
    jitter: float = 0.25
    retry_statuses: frozenset[int] = frozenset({429, 500, 502, 503, 504})
    max_rate_limit_wait: float = 120.0

    def __post_init__(self) -> None:
        if self.max_attempts < 1:
            raise ValueError("max_attempts must be >= 1")
        if self.base_delay < 0 or self.max_delay < 0 or self.max_rate_limit_wait < 0:
            raise ValueError("delays must be >= 0")
        if not 0 <= self.jitter < 1:
            raise ValueError("jitter must satisfy 0 <= jitter < 1")


class RateLimiter:
    """Enforce a minimum interval between request starts, per host, across all tasks."""

    def __init__(
        self,
        intervals: Mapping[str, float] | None = None,
        *,
        default_interval: float = 0.0,
        clock: Clock = time.monotonic,
        sleep: Sleep = asyncio.sleep,
    ) -> None:
        if default_interval < 0 or any(value < 0 for value in (intervals or {}).values()):
            raise ValueError("rate-limit intervals must be >= 0")
        self._intervals = {host.lower(): value for host, value in (intervals or {}).items()}
        self._default = default_interval
        self._clock = clock
        self._sleep = sleep
        self._locks: dict[str, asyncio.Lock] = {}
        self._next_slot: dict[str, float] = {}

    async def acquire(self, host: str) -> None:
        host = host.lower()
        interval = self._intervals.get(host, self._default)
        if interval <= 0:
            return
        lock = self._locks.setdefault(host, asyncio.Lock())
        async with lock:
            now = self._clock()
            start = max(now, self._next_slot.get(host, now))
            if start > now:
                await self._sleep(start - now)
            self._next_slot[host] = start + interval


def _error_detail(response: httpx.Response) -> str:
    """The server's own explanation of an error: a JSON ``message`` or the start of the body."""
    try:
        data = response.json()
    except ValueError:
        data = None
    message = data.get("message") if isinstance(data, dict) else None
    text = message if isinstance(message, str) and message else response.text
    return " ".join(text.split())[:200]


def _parse_float(value: str | None) -> float | None:
    if value is None:
        return None
    try:
        return float(value)
    except ValueError:
        return None


def _parse_retry_after(value: str | None, wall_now: float) -> float | None:
    """Parse a ``Retry-After`` header (delta-seconds or HTTP date) into seconds to wait."""
    if value is None:
        return None
    seconds = _parse_float(value.strip())
    if seconds is not None:
        return max(0.0, seconds)
    try:
        moment = parsedate_to_datetime(value)
    except (TypeError, ValueError):
        return None
    return max(0.0, moment.timestamp() - wall_now)


class ThrottledClient:
    """An ``httpx.AsyncClient`` wrapper implementing the policies described in the module docs."""

    def __init__(
        self,
        *,
        user_agent: str,
        intervals: Mapping[str, float] | None = None,
        host_concurrency: Mapping[str, int] | None = None,
        host_headers: Mapping[str, Mapping[str, str]] | None = None,
        retry: RetryPolicy | None = None,
        timeout: float = 30.0,
        transport: httpx.AsyncBaseTransport | None = None,
        clock: Clock = time.monotonic,
        wall_clock: Clock = time.time,
        sleep: Sleep = asyncio.sleep,
        rng: Callable[[], float] = random.random,
    ) -> None:
        if not user_agent.strip():
            raise ValueError("a descriptive User-Agent is required")
        self._user_agent = user_agent
        if any(limit < 1 for limit in (host_concurrency or {}).values()):
            raise ValueError("host concurrency limits must be >= 1")
        self._concurrency = {host.lower(): n for host, n in (host_concurrency or {}).items()}
        self._semaphores: dict[str, asyncio.Semaphore] = {}
        self._host_headers = {
            host.lower(): dict(headers) for host, headers in (host_headers or {}).items()
        }
        self._retry = retry or RetryPolicy()
        self._timeout = timeout
        self._transport = transport
        self._wall_clock = wall_clock
        self._sleep = sleep
        self._rng = rng
        self._limiter = RateLimiter(intervals, clock=clock, sleep=sleep)
        self._client: httpx.AsyncClient | None = None

    async def __aenter__(self) -> Self:
        self._client = httpx.AsyncClient(
            headers={"User-Agent": self._user_agent},
            timeout=self._timeout,
            transport=self._transport,
            follow_redirects=True,
        )
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None

    def _slot(self, host: str) -> AbstractAsyncContextManager[None]:
        """A context manager limiting in-flight requests to ``host`` (a no-op if uncapped)."""
        limit = self._concurrency.get(host)
        if limit is None:
            return nullcontext()
        return self._semaphores.setdefault(host, asyncio.Semaphore(limit))

    def _backoff(self, attempt: int) -> float:
        policy = self._retry
        base = min(policy.max_delay, policy.base_delay * 2.0 ** (attempt - 1))
        spread = policy.jitter * (2 * self._rng() - 1)
        return max(0.0, base * (1 + spread))

    def _retry_delay(self, response: httpx.Response, attempt: int) -> float | None:
        """Seconds to wait before retrying, or ``None`` if the response is not retryable."""
        policy = self._retry
        status = response.status_code
        headers = response.headers
        retry_after = _parse_retry_after(headers.get("retry-after"), self._wall_clock())

        if retry_after is not None and (status in policy.retry_statuses or status == 403):
            wait = retry_after
        elif status in (403, 429) and headers.get("x-ratelimit-remaining") == "0":
            reset = _parse_float(headers.get("x-ratelimit-reset"))
            if reset is None:
                wait = self._backoff(attempt)
            else:
                wait = max(0.0, reset - self._wall_clock()) + 1.0
        elif status in policy.retry_statuses:
            return self._backoff(attempt)
        else:
            return None

        if wait > policy.max_rate_limit_wait:
            detail = _error_detail(response)
            raise RateLimitedError(
                f"server asked us to wait {wait:.0f}s (limit {policy.max_rate_limit_wait:.0f}s) "
                f"for {response.request.url.host}" + (f": {detail}" if detail else "")
            )
        return wait

    async def get(
        self,
        url: str,
        *,
        params: Params | None = None,
        headers: Mapping[str, str] | None = None,
    ) -> httpx.Response:
        """GET ``url`` with rate limiting and retries; return the successful response."""
        if self._client is None:
            raise RuntimeError("ThrottledClient must be used as an async context manager")
        host = (urlsplit(url).hostname or "").lower()
        merged = {**self._host_headers.get(host, {}), **(headers or {})}
        policy = self._retry
        failure = "no attempt was made"

        for attempt in range(1, policy.max_attempts + 1):
            async with self._slot(host):
                await self._limiter.acquire(host)
                try:
                    response = await self._client.get(url, params=params, headers=merged)
                except httpx.TransportError as error:
                    failure = f"{type(error).__name__}: {error}"
                    wait = self._backoff(attempt)
                else:
                    if response.is_success:
                        return response
                    if response.status_code == 404:
                        raise NotFoundError(f"404 Not Found: {url}")
                    maybe_wait = self._retry_delay(response, attempt)
                    if maybe_wait is None:
                        raise HttpStatusError(url, response.status_code, _error_detail(response))
                    failure = f"HTTP {response.status_code}"
                    wait = maybe_wait
            if attempt < policy.max_attempts:
                await self._sleep(wait)

        raise RetriesExhaustedError(
            f"giving up on {url} after {policy.max_attempts} attempts ({failure})"
        )

    async def get_json(
        self,
        url: str,
        *,
        params: Params | None = None,
        headers: Mapping[str, str] | None = None,
    ) -> Any:
        response = await self.get(url, params=params, headers=headers)
        try:
            return response.json()
        except ValueError as error:
            raise HttpError(f"invalid JSON from {url}") from error

    async def get_text(
        self,
        url: str,
        *,
        params: Params | None = None,
        headers: Mapping[str, str] | None = None,
    ) -> str:
        response = await self.get(url, params=params, headers=headers)
        return response.text
