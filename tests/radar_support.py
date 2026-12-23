"""Test support for the radar: a fake web, a fake clock and a client factory.

Everything here is deterministic and offline. ``FakeWeb`` is an ``httpx.MockTransport`` router that
records every request; ``FakeClock`` replaces real sleeping so rate limiting and retry schedules can
be asserted exactly instead of waited for.
"""

from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import httpx

from src.radar.http import RetryPolicy, ThrottledClient

FIXTURES = Path(__file__).resolve().parent / "fixtures"
Handler = Callable[[httpx.Request], httpx.Response]


def fixture_text(name: str) -> str:
    return (FIXTURES / name).read_text(encoding="utf-8")


def json_ok(data: Any, status: int = 200, headers: Mapping[str, str] | None = None) -> Handler:
    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(status, json=data, headers=dict(headers or {}))

    return handler


def text_ok(text: str, status: int = 200, headers: Mapping[str, str] | None = None) -> Handler:
    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(status, text=text, headers=dict(headers or {}))

    return handler


def status_only(status: int, headers: Mapping[str, str] | None = None) -> Handler:
    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(status, headers=dict(headers or {}))

    return handler


class FakeClock:
    """Virtual monotonic clock whose ``sleep`` advances time instantly and is recorded."""

    def __init__(self, start: float = 1_000.0, wall_start: float = 1_700_000_000.0) -> None:
        self.monotonic_now = start
        self.wall_now = wall_start
        self.sleeps: list[float] = []

    def monotonic(self) -> float:
        return self.monotonic_now

    def wall(self) -> float:
        return self.wall_now

    async def sleep(self, delay: float) -> None:
        self.sleeps.append(delay)
        self.monotonic_now += delay
        self.wall_now += delay


class FakeWeb:
    """Route ``(host, path)`` to handlers; unmatched requests answer 404 and are recorded."""

    def __init__(self) -> None:
        self.requests: list[httpx.Request] = []
        self.unmatched: list[str] = []
        self._routes: dict[tuple[str, str], Handler] = {}

    def route(self, host: str, path: str, handler: Handler) -> None:
        self._routes[(host, path)] = handler

    def _dispatch(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        handler = self._routes.get((request.url.host, request.url.path))
        if handler is None:
            self.unmatched.append(f"{request.url.host}{request.url.path}")
            return httpx.Response(404, json={"message": "Not Found"})
        return handler(request)

    def transport(self) -> httpx.MockTransport:
        return httpx.MockTransport(self._dispatch)

    def calls(self, host: str | None = None, path: str | None = None) -> list[httpx.Request]:
        return [
            request
            for request in self.requests
            if (host is None or request.url.host == host)
            and (path is None or request.url.path == path)
        ]


def make_client(
    web: FakeWeb,
    clock: FakeClock | None = None,
    *,
    intervals: Mapping[str, float] | None = None,
    host_concurrency: Mapping[str, int] | None = None,
    host_headers: Mapping[str, Mapping[str, str]] | None = None,
    retry: RetryPolicy | None = None,
    rng: float = 0.5,
) -> ThrottledClient:
    """A ThrottledClient wired to ``web`` with fake time. ``rng=0.5`` means zero jitter."""
    fake = clock or FakeClock()
    return ThrottledClient(
        user_agent="venture-ai-tests/0 tests@example.com",
        intervals=intervals,
        host_concurrency=host_concurrency,
        host_headers=host_headers,
        retry=retry,
        transport=web.transport(),
        clock=fake.monotonic,
        wall_clock=fake.wall,
        sleep=fake.sleep,
        rng=lambda: rng,
    )
