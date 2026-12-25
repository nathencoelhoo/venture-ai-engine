"""Tests for rate limiting, retries, server-directed waits and credential scoping."""

import asyncio
from email.utils import formatdate

import httpx
import pytest

from radar_support import (
    FakeClock,
    FakeWeb,
    Handler,
    json_ok,
    make_client,
    status_only,
    text_ok,
)
from src.radar.http import (
    HttpError,
    HttpStatusError,
    NotFoundError,
    RateLimitedError,
    RateLimiter,
    RetriesExhaustedError,
    RetryPolicy,
    ThrottledClient,
)


def sequence(*handlers: Handler) -> Handler:
    """Answer successive requests with successive handlers (the last one repeats)."""
    remaining = list(handlers)

    def handler(request: httpx.Request) -> httpx.Response:
        current = remaining.pop(0) if len(remaining) > 1 else remaining[0]
        return current(request)

    return handler


# --------------------------------------------------------------------------------------
# Rate limiting
# --------------------------------------------------------------------------------------


def test_requests_to_a_limited_host_are_spaced_by_the_interval() -> None:
    async def scenario() -> list[float]:
        web, clock = FakeWeb(), FakeClock()
        web.route("slow.test", "/x", json_ok({"ok": True}))
        async with make_client(web, clock, intervals={"slow.test": 2.0}) as client:
            for _ in range(3):
                await client.get_json("https://slow.test/x")
        return clock.sleeps

    assert asyncio.run(scenario()) == [2.0, 2.0]


def test_concurrent_requests_to_one_host_are_serialised_but_hosts_are_independent() -> None:
    async def scenario() -> tuple[list[float], int]:
        web, clock = FakeWeb(), FakeClock()
        web.route("slow.test", "/x", json_ok({}))
        web.route("fast.test", "/x", json_ok({}))
        async with make_client(web, clock, intervals={"slow.test": 3.0}) as client:
            await asyncio.gather(
                *[client.get_json("https://slow.test/x") for _ in range(3)],
                *[client.get_json("https://fast.test/x") for _ in range(5)],
            )
        return clock.sleeps, len(web.requests)

    sleeps, total = asyncio.run(scenario())
    assert sorted(sleeps) == [3.0, 3.0]  # first slow request is immediate; fast host never waits
    assert total == 8


def test_rate_limiter_validation_and_zero_interval() -> None:
    with pytest.raises(ValueError, match=">= 0"):
        RateLimiter({"a.test": -1.0})

    async def scenario() -> list[float]:
        clock = FakeClock()
        limiter = RateLimiter({"a.test": 0.0}, clock=clock.monotonic, sleep=clock.sleep)
        for _ in range(3):
            await limiter.acquire("a.test")
        return clock.sleeps

    assert asyncio.run(scenario()) == []


def test_host_concurrency_cap_never_allows_overlapping_requests() -> None:
    """arXiv's terms require a single connection at a time: model that with a cap of one."""

    async def scenario(limit: int | None) -> int:
        in_flight = 0
        peak = 0

        async def handler(request: httpx.Request) -> httpx.Response:
            nonlocal in_flight, peak
            in_flight += 1
            peak = max(peak, in_flight)
            for _ in range(5):
                await asyncio.sleep(0)  # let the other tasks run while this one is "in flight"
            in_flight -= 1
            return httpx.Response(200, json={})

        clock = FakeClock()
        caps = {"arxiv.test": limit} if limit is not None else None
        client = ThrottledClient(
            user_agent="venture-ai-tests/0 tests@example.com",
            host_concurrency=caps,
            transport=httpx.MockTransport(handler),
            clock=clock.monotonic,
            wall_clock=clock.wall,
            sleep=clock.sleep,
        )
        async with client:
            await asyncio.gather(*[client.get_json("https://arxiv.test/q") for _ in range(6)])
        return peak

    assert asyncio.run(scenario(None)) > 1  # without a cap the requests do overlap
    assert asyncio.run(scenario(1)) == 1
    assert asyncio.run(scenario(2)) == 2


def test_host_concurrency_limits_must_be_positive() -> None:
    with pytest.raises(ValueError, match="concurrency"):
        ThrottledClient(user_agent="x y", host_concurrency={"a.test": 0})


# --------------------------------------------------------------------------------------
# Retries and backoff
# --------------------------------------------------------------------------------------


def test_server_errors_are_retried_with_exponential_backoff() -> None:
    async def scenario() -> tuple[object, list[float], int]:
        web, clock = FakeWeb(), FakeClock()
        web.route(
            "api.test",
            "/x",
            sequence(status_only(503), status_only(502), json_ok({"ok": 1})),
        )
        async with make_client(web, clock, retry=RetryPolicy(base_delay=1.0)) as client:
            data = await client.get_json("https://api.test/x")
        return data, clock.sleeps, len(web.requests)

    data, sleeps, attempts = asyncio.run(scenario())
    assert data == {"ok": 1}
    assert sleeps == [1.0, 2.0]
    assert attempts == 3


def test_backoff_is_capped_and_jitter_stays_within_bounds() -> None:
    async def run(rng: float) -> list[float]:
        web, clock = FakeWeb(), FakeClock()
        web.route("api.test", "/x", status_only(500))
        policy = RetryPolicy(max_attempts=5, base_delay=10.0, max_delay=25.0, jitter=0.2)
        async with make_client(web, clock, retry=policy, rng=rng) as client:
            with pytest.raises(RetriesExhaustedError):
                await client.get("https://api.test/x")
        return clock.sleeps

    assert asyncio.run(run(0.5)) == [10.0, 20.0, 25.0, 25.0]  # capped at max_delay
    assert asyncio.run(run(0.0)) == pytest.approx([8.0, 16.0, 20.0, 20.0])  # -20% jitter
    assert asyncio.run(run(1.0)) == pytest.approx([12.0, 24.0, 30.0, 30.0])  # +20% jitter


def test_exhausted_retries_raise_with_the_last_status() -> None:
    async def scenario() -> None:
        web = FakeWeb()
        web.route("api.test", "/x", status_only(503))
        async with make_client(web, retry=RetryPolicy(max_attempts=3)) as client:
            await client.get("https://api.test/x")

    with pytest.raises(RetriesExhaustedError, match="3 attempts.*HTTP 503"):
        asyncio.run(scenario())


def test_transport_errors_and_timeouts_are_retried() -> None:
    async def scenario() -> tuple[object, int]:
        web = FakeWeb()
        calls = {"n": 0}

        def flaky(request: httpx.Request) -> httpx.Response:
            calls["n"] += 1
            if calls["n"] == 1:
                raise httpx.ConnectError("boom", request=request)
            if calls["n"] == 2:
                raise httpx.ReadTimeout("slow", request=request)
            return httpx.Response(200, json={"ok": True})

        web.route("api.test", "/x", flaky)
        async with make_client(web) as client:
            return await client.get_json("https://api.test/x"), calls["n"]

    data, attempts = asyncio.run(scenario())
    assert data == {"ok": True}
    assert attempts == 3


def test_a_single_attempt_policy_never_sleeps() -> None:
    async def scenario() -> list[float]:
        web, clock = FakeWeb(), FakeClock()
        web.route("api.test", "/x", status_only(500))
        async with make_client(web, clock, retry=RetryPolicy(max_attempts=1)) as client:
            with pytest.raises(RetriesExhaustedError):
                await client.get("https://api.test/x")
        return clock.sleeps

    assert asyncio.run(scenario()) == []


# --------------------------------------------------------------------------------------
# Non-retryable statuses
# --------------------------------------------------------------------------------------


def test_404_raises_not_found_without_retrying() -> None:
    async def scenario() -> int:
        web = FakeWeb()
        web.route("api.test", "/x", status_only(404))
        async with make_client(web) as client:
            with pytest.raises(NotFoundError):
                await client.get("https://api.test/x")
        return len(web.requests)

    assert asyncio.run(scenario()) == 1


@pytest.mark.parametrize("status", [400, 401, 403, 422])
def test_client_errors_without_rate_limit_hints_are_not_retried(status: int) -> None:
    async def scenario() -> int:
        web = FakeWeb()
        web.route("api.test", "/x", status_only(status))
        async with make_client(web) as client:
            with pytest.raises(HttpStatusError) as info:
                await client.get("https://api.test/x")
            assert info.value.status_code == status
        return len(web.requests)

    assert asyncio.run(scenario()) == 1


def test_errors_include_the_servers_own_explanation() -> None:
    async def fail(handler: Handler) -> HttpStatusError:
        web = FakeWeb()
        web.route("api.test", "/x", handler)
        async with make_client(web) as client:
            with pytest.raises(HttpStatusError) as info:
                await client.get("https://api.test/x")
        return info.value

    json_error = asyncio.run(fail(json_ok({"message": "Requires authentication"}, status=401)))
    assert json_error.detail == "Requires authentication"
    assert str(json_error) == "HTTP 401 from https://api.test/x: Requires authentication"

    text_error = asyncio.run(fail(text_ok("  bad\n   gateway  \n", status=422)))
    assert text_error.detail == "bad gateway"

    long_error = asyncio.run(fail(text_ok("x" * 5000, status=400)))
    assert len(long_error.detail) == 200

    empty = asyncio.run(fail(status_only(401)))
    assert empty.detail == ""
    assert str(empty) == "HTTP 401 from https://api.test/x"  # no dangling colon


def test_rate_limit_errors_include_the_servers_explanation() -> None:
    async def scenario() -> None:
        web, clock = FakeWeb(), FakeClock()
        limited = json_ok(
            {"message": "API rate limit exceeded for 1.2.3.4"},
            status=403,
            headers={
                "X-RateLimit-Remaining": "0",
                "X-RateLimit-Reset": str(int(clock.wall_now) + 3_000),
            },
        )
        web.route("api.test", "/x", limited)
        async with make_client(web, clock) as client:
            await client.get("https://api.test/x")

    with pytest.raises(RateLimitedError, match="API rate limit exceeded for 1.2.3.4"):
        asyncio.run(scenario())


def test_invalid_json_is_an_http_error() -> None:
    async def scenario() -> None:
        web = FakeWeb()
        web.route("api.test", "/x", text_ok("<html>not json</html>"))
        async with make_client(web) as client:
            await client.get_json("https://api.test/x")

    with pytest.raises(HttpError, match="invalid JSON"):
        asyncio.run(scenario())


def test_get_text_returns_the_body() -> None:
    async def scenario() -> str:
        web = FakeWeb()
        web.route("api.test", "/x", text_ok("<feed/>"))
        async with make_client(web) as client:
            return await client.get_text("https://api.test/x")

    assert asyncio.run(scenario()) == "<feed/>"


# --------------------------------------------------------------------------------------
# Server-directed waits
# --------------------------------------------------------------------------------------


def test_retry_after_seconds_is_honoured() -> None:
    async def scenario() -> list[float]:
        web, clock = FakeWeb(), FakeClock()
        web.route(
            "api.test",
            "/x",
            sequence(status_only(429, {"Retry-After": "7"}), json_ok({"ok": 1})),
        )
        async with make_client(web, clock) as client:
            await client.get_json("https://api.test/x")
        return clock.sleeps

    assert asyncio.run(scenario()) == [7.0]


def test_retry_after_http_date_is_honoured() -> None:
    async def scenario() -> list[float]:
        web, clock = FakeWeb(), FakeClock()
        when = formatdate(clock.wall_now + 12, usegmt=True)
        web.route(
            "api.test",
            "/x",
            sequence(status_only(503, {"Retry-After": when}), json_ok({"ok": 1})),
        )
        async with make_client(web, clock) as client:
            await client.get_json("https://api.test/x")
        return clock.sleeps

    (waited,) = asyncio.run(scenario())
    assert waited == pytest.approx(12.0, abs=1.0)


def test_github_primary_rate_limit_waits_until_reset() -> None:
    async def scenario() -> list[float]:
        web, clock = FakeWeb(), FakeClock()
        reset = str(int(clock.wall_now) + 30)
        limited = status_only(403, {"X-RateLimit-Remaining": "0", "X-RateLimit-Reset": reset})
        web.route("api.test", "/x", sequence(limited, json_ok({"ok": 1})))
        async with make_client(web, clock) as client:
            await client.get_json("https://api.test/x")
        return clock.sleeps

    (waited,) = asyncio.run(scenario())
    assert waited == pytest.approx(31.0, abs=1.0)  # until reset, plus one second of slack


def test_waits_longer_than_the_limit_raise_instead_of_sleeping() -> None:
    async def scenario() -> list[float]:
        web, clock = FakeWeb(), FakeClock()
        reset = str(int(clock.wall_now) + 3_000)
        web.route(
            "api.test",
            "/x",
            status_only(403, {"X-RateLimit-Remaining": "0", "X-RateLimit-Reset": reset}),
        )
        async with make_client(web, clock, retry=RetryPolicy(max_rate_limit_wait=120)) as client:
            with pytest.raises(RateLimitedError, match="asked us to wait"):
                await client.get("https://api.test/x")
        return clock.sleeps

    assert asyncio.run(scenario()) == []


def test_huge_retry_after_raises_rate_limited() -> None:
    async def scenario() -> None:
        web = FakeWeb()
        web.route("api.test", "/x", status_only(429, {"Retry-After": "86400"}))
        async with make_client(web) as client:
            await client.get("https://api.test/x")

    with pytest.raises(RateLimitedError):
        asyncio.run(scenario())


def test_rate_limit_without_reset_header_falls_back_to_backoff() -> None:
    async def scenario() -> list[float]:
        web, clock = FakeWeb(), FakeClock()
        limited = status_only(403, {"X-RateLimit-Remaining": "0"})
        web.route("api.test", "/x", sequence(limited, json_ok({"ok": 1})))
        async with make_client(web, clock, retry=RetryPolicy(base_delay=2.0)) as client:
            await client.get_json("https://api.test/x")
        return clock.sleeps

    assert asyncio.run(scenario()) == [2.0]


# --------------------------------------------------------------------------------------
# Headers and credentials
# --------------------------------------------------------------------------------------


def test_credentials_are_only_sent_to_their_own_host() -> None:
    async def scenario() -> FakeWeb:
        web = FakeWeb()
        web.route("api.github.test", "/a", json_ok({}))
        web.route("other.test", "/b", json_ok({}))
        headers = {"api.github.test": {"Authorization": "Bearer secret-token"}}
        async with make_client(web, host_headers=headers) as client:
            await client.get_json("https://api.github.test/a")
            await client.get_json("https://other.test/b")
        return web

    web = asyncio.run(scenario())
    (to_github,) = web.calls("api.github.test")
    (to_other,) = web.calls("other.test")
    assert to_github.headers["authorization"] == "Bearer secret-token"
    assert "authorization" not in to_other.headers


def test_user_agent_is_always_sent_and_request_headers_override_host_defaults() -> None:
    async def scenario() -> FakeWeb:
        web = FakeWeb()
        web.route("api.test", "/x", json_ok({}))
        defaults = {"api.test": {"Accept": "application/json"}}
        async with make_client(web, host_headers=defaults) as client:
            await client.get_json("https://api.test/x", headers={"Accept": "application/special"})
        return web

    (request,) = asyncio.run(scenario()).requests
    assert request.headers["user-agent"] == "venture-ai-tests/0 tests@example.com"
    assert request.headers["accept"] == "application/special"


def test_query_parameters_are_sent() -> None:
    async def scenario() -> httpx.Request:
        web = FakeWeb()
        web.route("api.test", "/x", json_ok({}))
        async with make_client(web) as client:
            await client.get_json(
                "https://api.test/x", params={"per_page": 100, "expand[]": ["downloads", "likes"]}
            )
        return web.requests[0]

    request = asyncio.run(scenario())
    assert request.url.params["per_page"] == "100"
    assert request.url.params.get_list("expand[]") == ["downloads", "likes"]


# --------------------------------------------------------------------------------------
# Construction and lifecycle
# --------------------------------------------------------------------------------------


def test_using_the_client_outside_its_context_is_an_error() -> None:
    async def scenario() -> None:
        client = make_client(FakeWeb())
        await client.get("https://api.test/x")

    with pytest.raises(RuntimeError, match="async context manager"):
        asyncio.run(scenario())


def test_a_user_agent_is_mandatory() -> None:
    with pytest.raises(ValueError, match="User-Agent"):
        ThrottledClient(user_agent="  ")


@pytest.mark.parametrize(
    "kwargs",
    [
        {"max_attempts": 0},
        {"base_delay": -1.0},
        {"jitter": 1.0},
        {"jitter": -0.1},
        {"max_rate_limit_wait": -5.0},
    ],
)
def test_retry_policy_validation(kwargs: dict[str, float]) -> None:
    with pytest.raises(ValueError):
        RetryPolicy(**kwargs)  # type: ignore[arg-type]
