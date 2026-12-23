"""Shared radar types: raw signals, company targets and the collector contract."""

import math
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, Protocol

from src.core.database import SIGNAL_SOURCES, SIGNAL_TYPES
from src.radar.http import ThrottledClient


class CollectorError(RuntimeError):
    """A collector could not produce any usable data (bad identifier, malformed response...)."""


def utc_now() -> datetime:
    """Current UTC time as a naive datetime (the database stores naive UTC timestamps)."""
    return datetime.now(UTC).replace(tzinfo=None)


def to_naive_utc(value: datetime) -> datetime:
    if value.tzinfo is None:
        return value
    return value.astimezone(UTC).replace(tzinfo=None)


def parse_timestamp(text: str) -> datetime:
    """Parse an ISO-8601 timestamp or date (a trailing ``Z`` is accepted) into naive UTC."""
    return to_naive_utc(datetime.fromisoformat(text.strip().replace("Z", "+00:00")))


@dataclass(frozen=True, slots=True)
class RawSignal:
    """One observation, ready to be written to the ``signals`` table."""

    signal_type: str
    source: str
    value: float
    unit: str
    observed_at: datetime
    source_ref: str = ""
    window_days: int | None = None
    payload: Mapping[str, Any] | None = None

    def __post_init__(self) -> None:
        if self.signal_type not in SIGNAL_TYPES:
            raise ValueError(f"unknown signal type {self.signal_type!r}")
        if self.source not in SIGNAL_SOURCES:
            raise ValueError(f"unknown signal source {self.source!r}")
        if not math.isfinite(self.value):
            raise ValueError("signal value must be finite")
        if self.observed_at.tzinfo is not None:
            raise ValueError("observed_at must be a naive UTC datetime")
        if self.window_days is not None and self.window_days <= 0:
            raise ValueError("window_days must be positive")


@dataclass(frozen=True, slots=True)
class CompanyTarget:
    """Everything the collectors need to know about one company."""

    company_id: int
    name: str
    github_org: str | None = None
    github_repos: tuple[str, ...] = ()
    huggingface_org: str | None = None
    sec_cik: str | None = None
    arxiv_queries: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class CollectorOutput:
    signals: tuple[RawSignal, ...]
    warnings: tuple[str, ...] = ()


class Collector(Protocol):
    """A source-specific collector."""

    name: str

    def applies_to(self, target: CompanyTarget) -> bool:
        """Whether the target has the identifiers this collector needs."""
        ...

    async def collect(
        self, target: CompanyTarget, client: ThrottledClient, now: datetime
    ) -> CollectorOutput:
        """Fetch signals. Raise ``CollectorError`` or an ``HttpError`` if nothing usable."""
        ...
