"""Tests for explainable scoring (hand-computed) and the concurrent, idempotent runner."""

import asyncio
from collections.abc import Iterator
from datetime import datetime, timedelta

import polars as pl
import pytest

from radar_support import FakeWeb, json_ok, make_client, status_only
from src.core.database import Database
from src.radar.collectors.github import GitHubCollector
from src.radar.collectors.huggingface import HuggingFaceCollector
from src.radar.http import RetryPolicy, ThrottledClient
from src.radar.models import (
    Collector,
    CollectorOutput,
    CompanyTarget,
    RawSignal,
)
from src.radar.runner import RunOutcome, run_collectors
from src.radar.scoring import (
    DEFAULT_WEIGHTS,
    load_metrics,
    score_companies,
    score_components,
)
from src.radar.store import insert_signals, load_targets

NOW = datetime(2026, 6, 15, 12, 0, 0)


@pytest.fixture
def db() -> Iterator[Database]:
    database = Database(":memory:")
    database.migrate()
    yield database
    database.close()


def metrics(rows: list[tuple[int, str, str, float]]) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "company_id": [row[0] for row in rows],
            "company": [row[1] for row in rows],
            "signal_type": [row[2] for row in rows],
            "value": [row[3] for row in rows],
            "observed_at": [NOW for _ in rows],
            "references": [1 for _ in rows],
        }
    )


# --------------------------------------------------------------------------------------
# Scoring
# --------------------------------------------------------------------------------------


def test_default_weights_sum_to_one() -> None:
    assert sum(DEFAULT_WEIGHTS.values()) == pytest.approx(1.0)


def test_percentiles_and_composites_match_hand_computation() -> None:
    frame = metrics(
        [
            (1, "A", "github_stars_velocity", 10.0),
            (2, "B", "github_stars_velocity", 20.0),
            (3, "C", "github_stars_velocity", 30.0),
            (1, "A", "hf_downloads", 50.0),
            (2, "B", "hf_downloads", 100.0),
        ]
    )
    components = score_components(frame)
    percentile = {
        (row["company"], row["signal_type"]): row["percentile"]
        for row in components.iter_rows(named=True)
    }
    # velocity cohort of 3: ranks 1,2,3 -> (r - 0.5) / 3 * 100
    assert percentile[("A", "github_stars_velocity")] == pytest.approx(100 * 0.5 / 3)
    assert percentile[("B", "github_stars_velocity")] == pytest.approx(50.0)
    assert percentile[("C", "github_stars_velocity")] == pytest.approx(100 * 2.5 / 3)
    # downloads cohort of 2: ranks 1,2 -> 25 and 75
    assert percentile[("A", "hf_downloads")] == pytest.approx(25.0)
    assert percentile[("B", "hf_downloads")] == pytest.approx(75.0)

    summary = score_companies(components)
    scores = {row["company"]: row for row in summary.iter_rows(named=True)}
    # A: (0.30 * 16.667 + 0.20 * 25) / 0.50 = 20 ; B: (0.30 * 50 + 0.20 * 75) / 0.50 = 60
    assert scores["A"]["score"] == pytest.approx(20.0)
    assert scores["B"]["score"] == pytest.approx(60.0)
    # C only has velocity: 83.33, and only 30% of the weight is observed
    assert scores["C"]["score"] == pytest.approx(100 * 2.5 / 3)
    assert scores["C"]["coverage"] == pytest.approx(0.30)
    assert scores["A"]["coverage"] == pytest.approx(0.50)
    assert scores["C"]["signals"] == 1
    assert scores["A"]["min_cohort"] == 2
    assert summary["company"].to_list() == ["C", "B", "A"]  # best first


def test_tied_values_share_a_percentile() -> None:
    frame = metrics(
        [
            (1, "A", "github_stars", 5.0),
            (2, "B", "github_stars", 5.0),
            (3, "C", "github_stars", 9.0),
        ]
    )
    percentile = {
        row["company"]: row["percentile"] for row in score_components(frame).iter_rows(named=True)
    }
    assert percentile["A"] == percentile["B"] == pytest.approx(100 * 1.0 / 3)
    assert percentile["C"] == pytest.approx(100 * 2.5 / 3)


def test_metrics_nobody_else_has_are_reported_but_not_scored() -> None:
    frame = metrics([(1, "Solo", "github_stars", 123.0), (1, "Solo", "hf_likes", 9.0)])
    components = score_components(frame)
    assert components["percentile"].null_count() == 2  # shown, but not ranked
    assert components["cohort_size"].to_list() == [1, 1]

    (row,) = score_companies(components).iter_rows(named=True)
    assert row["score"] is None
    assert row["coverage"] == 0.0
    assert (row["signals"], row["ranked"], row["min_cohort"]) == (2, 0, 1)


def test_exclusive_data_does_not_drag_a_strong_company_toward_the_middle() -> None:
    """Regression: unrankable metrics once scored a neutral 50 and flipped this ranking."""
    frame = metrics(
        [
            # both companies are comparable on stars and velocity; Big is clearly stronger
            (1, "Big", "github_stars", 4200.0),
            (2, "Small", "github_stars", 900.0),
            (1, "Big", "github_stars_velocity", 60.0),
            (2, "Small", "github_stars_velocity", 6.0),
            # Big alone has these: they must neither help nor hurt
            (1, "Big", "hf_downloads", 240_000.0),
            (1, "Big", "sec_form_d", 18_500_000.0),
            (1, "Big", "arxiv_papers", 2.0),
        ]
    )
    summary = score_companies(score_components(frame))
    scores = {row["company"]: row for row in summary.iter_rows(named=True)}
    assert summary["company"].to_list() == ["Big", "Small"]
    # Big: stars 75 and velocity 75 -> (0.10*75 + 0.30*75) / 0.40 = 75 ; Small: 25
    assert scores["Big"]["score"] == pytest.approx(75.0)
    assert scores["Small"]["score"] == pytest.approx(25.0)
    assert (scores["Big"]["ranked"], scores["Big"]["signals"]) == (2, 5)
    assert scores["Big"]["coverage"] == pytest.approx(0.40)  # only ranked weight counts


def test_companies_without_a_score_sort_last() -> None:
    frame = metrics(
        [
            (1, "Ranked A", "github_stars", 10.0),
            (2, "Ranked B", "github_stars", 20.0),
            (3, "Unranked", "sec_form_d", 5e6),
        ]
    )
    summary = score_companies(score_components(frame))
    assert summary["company"].to_list() == ["Ranked B", "Ranked A", "Unranked"]
    assert summary["score"].to_list()[-1] is None


def test_unknown_signal_types_are_ignored_and_empty_input_is_handled() -> None:
    frame = metrics([(1, "A", "sec_form_d", 5e6), (1, "A", "not_a_weighted_signal", 1.0)])
    components = score_components(frame)
    assert components["signal_type"].to_list() == ["sec_form_d"]

    empty = metrics([])
    assert score_components(empty).is_empty()
    assert score_companies(score_components(empty)).is_empty()


def test_weights_must_be_positive() -> None:
    with pytest.raises(ValueError, match="positive"):
        score_components(metrics([(1, "A", "github_stars", 1.0)]), {"github_stars": 0.0})


def test_scoring_is_deterministic() -> None:
    frame = metrics([(i, f"C{i}", "github_stars", float(i * 7 % 5)) for i in range(1, 8)])
    first = score_companies(score_components(frame))
    second = score_companies(score_components(frame))
    assert first.equals(second)


def test_load_metrics_uses_the_latest_observation_per_reference(db: Database) -> None:
    company = db.get_or_create_company("Acme")
    earlier, later = NOW - timedelta(days=7), NOW

    def put(signal_type: str, source: str, ref: str, value: float, at: datetime) -> RawSignal:
        return RawSignal(signal_type, source, value, "u", at, source_ref=ref)

    insert_signals(
        db,
        company,
        [
            put("github_stars", "github", "acme/a", 100, earlier),
            put("github_stars", "github", "acme/a", 150, later),  # supersedes the line above
            put("github_stars", "github", "acme/b", 40, earlier),  # only observation of b
            put("sec_form_d", "sec_edgar", "0001-26-1", 4e6, earlier),
            put("sec_form_d", "sec_edgar", "0001-26-2", 6.5e6, later),  # amendment, cumulative
            put("arxiv_papers", "arxiv", "all:x", 3, later),
            put("arxiv_papers", "arxiv", "all:y", 2, later),
        ],
    )
    frame = load_metrics(db)
    values = {row["signal_type"]: row for row in frame.iter_rows(named=True)}
    assert values["github_stars"]["value"] == 190.0  # 150 (latest a) + 40 (b)
    assert values["github_stars"]["references"] == 2
    assert values["sec_form_d"]["value"] == 6.5e6  # max, not sum: amendments restate totals
    assert values["arxiv_papers"]["value"] == 5.0  # summed across queries
    assert frame.height == 3


def test_load_metrics_on_an_empty_database_has_the_expected_columns(db: Database) -> None:
    frame = load_metrics(db)
    assert frame.is_empty()
    assert {"company_id", "company", "signal_type", "value"} <= set(frame.columns)


# --------------------------------------------------------------------------------------
# Runner
# --------------------------------------------------------------------------------------


def github_web() -> FakeWeb:
    web = FakeWeb()
    repo = {"full_name": "acme/engine", "stargazers_count": 12}
    web.route("api.github.com", "/repos/acme/engine", json_ok(repo))
    web.route("api.github.com", "/repos/acme/engine/stargazers", json_ok([]))
    return web


def two_companies(db: Database) -> list[CompanyTarget]:
    acme = db.get_or_create_company("Acme", huggingface_org="acme-hf")
    db.conn.execute(
        "INSERT INTO radar_targets (company_id, target_type, value) VALUES (?, 'github_repo', ?)",
        [acme, "acme/engine"],
    )
    db.get_or_create_company("Bare Co")
    return load_targets(db)


async def execute(
    db: Database,
    targets: list[CompanyTarget],
    collectors: list[Collector],
    web: FakeWeb,
    *,
    now: datetime = NOW,
    concurrency: int = 4,
    retry: RetryPolicy | None = None,
) -> list[RunOutcome]:
    async with make_client(web, retry=retry) as client:
        return await run_collectors(
            db,
            targets,
            collectors,
            client,
            now=now,
            concurrency=concurrency,
            clock=lambda: NOW,
        )


def test_runner_collects_stores_logs_and_skips_companies_without_identifiers(db: Database) -> None:
    web = github_web()
    model = {"id": "acme-hf/m", "downloads": 9, "likes": 1}
    web.route("huggingface.co", "/api/models", json_ok([model]))
    web.route("huggingface.co", "/api/datasets", json_ok([]))
    targets = two_companies(db)

    outcomes = asyncio.run(
        execute(db, targets, [GitHubCollector(), HuggingFaceCollector()], web)
    )

    summary = {(o.company, o.collector): (o.status, o.inserted) for o in outcomes}
    assert summary == {
        ("Acme", "github"): ("ok", 2),  # stars + velocity
        ("Acme", "huggingface"): ("ok", 2),  # downloads + likes
        ("Bare Co", "github"): ("skipped", 0),
        ("Bare Co", "huggingface"): ("skipped", 0),
    }
    assert [(o.company, o.collector) for o in outcomes] == sorted(summary)  # deterministic order
    assert db.count("signals") == 4
    runs = db.query_df("SELECT collector, status, signals_inserted FROM collector_runs")
    assert sorted(runs.rows()) == [("github", "ok", 2), ("huggingface", "ok", 2)]  # no skips


def test_rerunning_with_the_same_timestamp_is_a_no_op(db: Database) -> None:
    web = github_web()
    targets = two_companies(db)
    first = asyncio.run(execute(db, targets, [GitHubCollector()], web))
    second = asyncio.run(execute(db, targets, [GitHubCollector()], web))

    acme_first = next(o for o in first if o.company == "Acme")
    acme_second = next(o for o in second if o.company == "Acme")
    assert (acme_first.inserted, acme_first.duplicates) == (2, 0)
    assert (acme_second.inserted, acme_second.duplicates) == (0, 2)
    assert db.count("signals") == 2
    assert db.count("collector_runs") == 2  # both runs are logged


def test_rerunning_later_adds_new_time_stamped_observations(db: Database) -> None:
    web = github_web()
    targets = two_companies(db)
    asyncio.run(execute(db, targets, [GitHubCollector()], web, now=NOW))
    later = asyncio.run(execute(db, targets, [GitHubCollector()], web, now=NOW + timedelta(days=1)))
    assert next(o for o in later if o.company == "Acme").inserted == 2
    assert db.count("signals") == 4


def test_one_failing_collector_does_not_affect_the_others(db: Database) -> None:
    web = github_web()
    web.route("huggingface.co", "/api/models", status_only(500))
    targets = two_companies(db)

    outcomes = asyncio.run(
        execute(
            db,
            targets,
            [GitHubCollector(), HuggingFaceCollector()],
            web,
            retry=RetryPolicy(max_attempts=2),
        )
    )
    summary = {(o.company, o.collector): o.status for o in outcomes}
    assert summary[("Acme", "github")] == "ok"
    assert summary[("Acme", "huggingface")] == "failed"
    failed = next(o for o in outcomes if o.status == "failed")
    assert "RetriesExhaustedError" in failed.detail
    assert db.count("signals") == 2  # github's signals were still stored
    row = db.query_df(
        "SELECT detail, signals_inserted FROM collector_runs WHERE status = 'failed'"
    ).to_dicts()
    assert row[0]["signals_inserted"] == 0
    assert "RetriesExhaustedError" in row[0]["detail"]


class ExplodingCollector:
    name = "explodes"

    def applies_to(self, target: CompanyTarget) -> bool:
        return True

    async def collect(
        self, target: CompanyTarget, client: ThrottledClient, now: datetime
    ) -> CollectorOutput:
        raise RuntimeError("bug in collector")


def test_unexpected_collector_exceptions_are_recorded_not_raised(db: Database) -> None:
    targets = two_companies(db)
    outcomes = asyncio.run(execute(db, targets, [ExplodingCollector()], FakeWeb()))
    assert {o.status for o in outcomes} == {"failed"}
    assert all("RuntimeError: bug in collector" in o.detail for o in outcomes)
    assert db.count("collector_runs") == 2


def test_collector_warnings_are_stored_in_the_run_log(db: Database) -> None:
    web = github_web()
    targets = two_companies(db)
    db.conn.execute(
        "INSERT INTO radar_targets (company_id, target_type, value) VALUES (?, 'github_repo', ?)",
        [targets[0].company_id, "acme/missing"],
    )
    outcomes = asyncio.run(execute(db, load_targets(db), [GitHubCollector()], web))
    acme = next(o for o in outcomes if o.company == "Acme")
    assert acme.status == "ok"
    assert "acme/missing was not found" in acme.detail
    stored = db.conn.execute("SELECT detail FROM collector_runs").fetchone()
    assert stored is not None and "acme/missing" in stored[0]


class CountingCollector:
    """Records the peak number of collections running at once."""

    name = "counting"

    def __init__(self) -> None:
        self.active = 0
        self.peak = 0

    def applies_to(self, target: CompanyTarget) -> bool:
        return True

    async def collect(
        self, target: CompanyTarget, client: ThrottledClient, now: datetime
    ) -> CollectorOutput:
        self.active += 1
        self.peak = max(self.peak, self.active)
        for _ in range(5):
            await asyncio.sleep(0)
        self.active -= 1
        signal = RawSignal("github_stars", "github", 1.0, "stars", now, source_ref=target.name)
        return CollectorOutput(signals=(signal,))


def test_concurrency_is_bounded(db: Database) -> None:
    for index in range(8):
        db.get_or_create_company(f"Co{index}")
    targets = load_targets(db)

    collector = CountingCollector()
    outcomes = asyncio.run(execute(db, targets, [collector], FakeWeb(), concurrency=3))
    assert collector.peak == 3
    assert [o.status for o in outcomes] == ["ok"] * 8

    serial = CountingCollector()
    tomorrow = NOW + timedelta(days=1)
    asyncio.run(execute(db, targets, [serial], FakeWeb(), concurrency=1, now=tomorrow))
    assert serial.peak == 1


def test_concurrency_must_be_positive(db: Database) -> None:
    with pytest.raises(ValueError, match="concurrency"):
        asyncio.run(execute(db, [], [], FakeWeb(), concurrency=0))
