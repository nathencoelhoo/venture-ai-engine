"""Run collectors concurrently, isolate failures and persist results idempotently."""

import asyncio
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Literal

from src.core.database import Database
from src.radar.http import ThrottledClient
from src.radar.models import Collector, CollectorOutput, CompanyTarget, utc_now
from src.radar.store import InsertCounts, insert_signals, record_run

Status = Literal["ok", "failed", "skipped"]


@dataclass(frozen=True, slots=True)
class RunOutcome:
    company: str
    collector: str
    status: Status
    inserted: int
    duplicates: int
    detail: str


async def run_collectors(
    db: Database,
    targets: Sequence[CompanyTarget],
    collectors: Sequence[Collector],
    client: ThrottledClient,
    *,
    now: datetime,
    concurrency: int = 4,
    clock: Callable[[], datetime] = utc_now,
) -> list[RunOutcome]:
    """Run every applicable (company, collector) pair and store what they return.

    * Pairs run concurrently, bounded by ``concurrency``; the client's per-host limiter still
      spaces requests to each host.
    * One failing pair never affects the others; its error is recorded in ``collector_runs``.
    * Signals are inserted with ``ON CONFLICT DO NOTHING``: re-running with the same ``now`` is a
      no-op, and re-running later adds new time-stamped observations.
    * Pairs for which the company has no identifier are reported as ``skipped`` (not logged).
    """
    if concurrency < 1:
        raise ValueError("concurrency must be >= 1")
    semaphore = asyncio.Semaphore(concurrency)
    outcomes: list[RunOutcome] = []
    jobs: list[tuple[CompanyTarget, Collector]] = []
    for target in targets:
        for collector in collectors:
            if collector.applies_to(target):
                jobs.append((target, collector))
            else:
                outcomes.append(
                    RunOutcome(target.name, collector.name, "skipped", 0, 0, "no identifier")
                )

    async def execute(
        target: CompanyTarget, collector: Collector
    ) -> tuple[CompanyTarget, Collector, datetime, CollectorOutput | None, str]:
        started = clock()
        async with semaphore:
            try:
                output = await collector.collect(target, client, now)
            except Exception as error:  # a collector bug must not abort the other pairs
                return target, collector, started, None, f"{type(error).__name__}: {error}"
        return target, collector, started, output, ""

    tasks = [asyncio.ensure_future(execute(target, collector)) for target, collector in jobs]
    for finished in asyncio.as_completed(tasks):
        target, collector, started, output, error = await finished
        if output is None:
            record_run(
                db,
                target.company_id,
                collector.name,
                "failed",
                started,
                max(started, clock()),
                InsertCounts(0, 0),
                error,
            )
            outcomes.append(RunOutcome(target.name, collector.name, "failed", 0, 0, error))
            continue
        counts = insert_signals(db, target.company_id, output.signals)
        detail = "; ".join(output.warnings)
        record_run(
            db,
            target.company_id,
            collector.name,
            "ok",
            started,
            max(started, clock()),
            counts,
            detail or None,
        )
        outcomes.append(
            RunOutcome(
                target.name, collector.name, "ok", counts.inserted, counts.duplicates, detail
            )
        )
    outcomes.sort(key=lambda item: (item.company, item.collector))
    return outcomes
