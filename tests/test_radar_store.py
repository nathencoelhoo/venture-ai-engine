"""Tests for radar persistence (targets, signals, run log, candidates) and entity resolution."""

import asyncio
import json
from collections.abc import Iterator
from datetime import datetime, timedelta
from decimal import Decimal

import duckdb
import pytest

from radar_support import FakeWeb, json_ok, make_client
from src.core.database import Database
from src.radar.models import RawSignal
from src.radar.resolve import (
    discover_github_orgs,
    domains_match,
    host_of,
    name_similarity,
    normalize_name,
    score_org_match,
)
from src.radar.store import (
    InsertCounts,
    add_target,
    find_company_id,
    insert_signals,
    list_candidates,
    load_targets,
    propose_candidate,
    record_run,
    require_company_id,
    resolve_candidate,
)

T0 = datetime(2026, 6, 1, 12, 0, 0)


@pytest.fixture
def db() -> Iterator[Database]:
    database = Database(":memory:")
    database.migrate()
    yield database
    database.close()


def stars(value: float = 10.0, ref: str = "acme/x", at: datetime = T0) -> RawSignal:
    return RawSignal("github_stars", "github", value, "stars", at, source_ref=ref)


# --------------------------------------------------------------------------------------
# Signals
# --------------------------------------------------------------------------------------


def test_insert_signals_counts_new_rows_and_skips_exact_duplicates(db: Database) -> None:
    company = db.get_or_create_company("Acme")
    first = insert_signals(db, company, [stars(), stars(ref="acme/y")])
    assert first == InsertCounts(inserted=2, duplicates=0)

    again = insert_signals(db, company, [stars(), stars(ref="acme/y")])
    assert again == InsertCounts(inserted=0, duplicates=2)
    assert db.count("signals") == 2


def test_a_new_observation_time_or_reference_is_a_new_row(db: Database) -> None:
    company = db.get_or_create_company("Acme")
    insert_signals(db, company, [stars()])
    counts = insert_signals(
        db, company, [stars(at=T0 + timedelta(days=1)), stars(ref="acme/other"), stars()]
    )
    assert counts == InsertCounts(inserted=2, duplicates=1)


def test_duplicates_inside_one_batch_are_counted(db: Database) -> None:
    company = db.get_or_create_company("Acme")
    counts = insert_signals(db, company, [stars(), stars(), stars()])
    assert counts == InsertCounts(inserted=1, duplicates=2)


def test_payload_is_stored_as_json_and_window_days_round_trips(db: Database) -> None:
    company = db.get_or_create_company("Acme")
    signal = RawSignal(
        "github_stars_velocity",
        "github",
        12.5,
        "stars/week",
        T0,
        source_ref="acme/x",
        window_days=7,
        payload={"repo": "acme/x", "when": T0, "flags": [True, None]},
    )
    insert_signals(db, company, [signal])
    row = db.query_df("SELECT payload, window_days, value FROM signals").to_dicts()[0]
    assert json.loads(row["payload"]) == {
        "repo": "acme/x",
        "when": str(T0),
        "flags": [True, None],
    }
    assert row["window_days"] == 7
    assert row["value"] == 12.5


def test_inserting_for_an_unknown_company_fails_and_stores_nothing(db: Database) -> None:
    with pytest.raises(duckdb.ConstraintException):
        insert_signals(db, 999, [stars()])
    assert db.count("signals") == 0


# --------------------------------------------------------------------------------------
# Targets
# --------------------------------------------------------------------------------------


def test_add_target_is_idempotent_and_validates_the_type(db: Database) -> None:
    company = db.get_or_create_company("Acme")
    assert add_target(db, company, "github_repo", "acme/engine") is True
    assert add_target(db, company, "github_repo", " acme/engine ") is False
    assert db.count("radar_targets") == 1
    with pytest.raises(ValueError, match="unknown target type"):
        add_target(db, company, "twitter", "acme")


def test_load_targets_merges_company_columns_with_radar_targets(db: Database) -> None:
    acme = db.get_or_create_company(
        "Acme", github_org="acme-ai", huggingface_org="acme-hf", sec_cik="0001234567"
    )
    add_target(db, acme, "github_repo", "acme-ai/engine")
    add_target(db, acme, "github_repo", "acme-ai/cli")
    add_target(db, acme, "arxiv_query", 'au:"Doe_J"')
    add_target(db, acme, "github_org", "ignored-because-column-is-set")

    beta = db.get_or_create_company("Beta")
    add_target(db, beta, "github_org", "beta-labs")
    add_target(db, beta, "huggingface_org", "beta-hf")
    add_target(db, beta, "sec_cik", "0000000042")

    db.get_or_create_company("Gamma")

    targets = {t.name: t for t in load_targets(db)}
    assert list(targets) == ["Acme", "Beta", "Gamma"]
    assert targets["Acme"].github_org == "acme-ai"
    assert targets["Acme"].github_repos == ("acme-ai/engine", "acme-ai/cli")
    assert targets["Acme"].arxiv_queries == ('au:"Doe_J"',)
    assert targets["Acme"].huggingface_org == "acme-hf"
    assert targets["Acme"].sec_cik == "0001234567"
    assert (targets["Beta"].github_org, targets["Beta"].huggingface_org) == ("beta-labs", "beta-hf")
    assert targets["Beta"].sec_cik == "0000000042"
    assert targets["Gamma"].github_org is None
    assert targets["Gamma"].github_repos == ()


def test_load_targets_can_filter_by_name_and_rejects_unknown_names(db: Database) -> None:
    db.get_or_create_company("Acme")
    db.get_or_create_company("Beta")
    assert [t.name for t in load_targets(db, ["Beta"])] == ["Beta"]
    assert load_targets(db, []) != []  # an empty filter means "everything"
    with pytest.raises(ValueError, match="unknown company: Nope"):
        load_targets(db, ["Acme", "Nope"])


def test_company_lookup_helpers(db: Database) -> None:
    company = db.get_or_create_company("Acme")
    assert find_company_id(db, "Acme") == company
    assert find_company_id(db, "Missing") is None
    assert require_company_id(db, "Acme") == company
    with pytest.raises(ValueError, match="unknown company 'Missing'"):
        require_company_id(db, "Missing")


# --------------------------------------------------------------------------------------
# Run log
# --------------------------------------------------------------------------------------


def test_record_run_writes_a_row_and_enforces_time_order(db: Database) -> None:
    company = db.get_or_create_company("Acme")
    run_id = record_run(
        db, company, "github", "ok", T0, T0 + timedelta(seconds=3), InsertCounts(4, 1), "note"
    )
    row = db.query_df("SELECT * FROM collector_runs WHERE id = ?", [run_id]).to_dicts()[0]
    assert (row["collector"], row["status"], row["signals_inserted"]) == ("github", "ok", 4)
    assert (row["signals_duplicate"], row["detail"]) == (1, "note")

    with pytest.raises(duckdb.ConstraintException):  # finished before started
        backwards = T0 - timedelta(seconds=1)
        record_run(db, company, "github", "ok", T0, backwards, InsertCounts(0, 0), None)
    with pytest.raises(duckdb.ConstraintException):  # unknown status
        record_run(db, company, "github", "maybe", T0, T0, InsertCounts(0, 0), None)


# --------------------------------------------------------------------------------------
# Candidates
# --------------------------------------------------------------------------------------


def test_candidates_are_queued_once_and_listed_best_first(db: Database) -> None:
    company = db.get_or_create_company("Acme")
    assert propose_candidate(db, company, "github_org", "acme-low", 0.55, ["weak"]) is True
    assert propose_candidate(db, company, "github_org", "acme-high", 0.95, ["strong", "domain"])
    assert propose_candidate(db, company, "github_org", "acme-low", 0.99, ["dup"]) is False

    pending = list_candidates(db)
    assert [c.external_id for c in pending] == ["acme-high", "acme-low"]
    assert pending[0].score == Decimal("0.9500")
    assert pending[0].reasons == ["strong", "domain"]
    assert pending[0].company == "Acme"
    assert pending[0].status == "pending"
    with pytest.raises(ValueError, match="unknown candidate source"):
        propose_candidate(db, company, "twitter", "x", 0.5, [])


def test_confirming_a_candidate_registers_it_as_a_radar_target(db: Database) -> None:
    company = db.get_or_create_company("Acme")
    propose_candidate(db, company, "github_org", "acme-ai", 0.9, ["name"])
    (candidate,) = list_candidates(db)

    resolved = resolve_candidate(db, candidate.id, accept=True)

    assert resolved.status == "confirmed"
    assert load_targets(db)[0].github_org == "acme-ai"
    assert list_candidates(db) == []  # no longer pending
    assert [c.status for c in list_candidates(db, status=None)] == ["confirmed"]
    resolved_at = db.conn.execute("SELECT resolved_at FROM entity_candidates").fetchone()
    assert resolved_at is not None and resolved_at[0] is not None


def test_rejecting_a_candidate_adds_no_target_and_blocks_requeueing(db: Database) -> None:
    company = db.get_or_create_company("Acme")
    propose_candidate(db, company, "github_org", "not-acme", 0.6, ["name"])
    (candidate,) = list_candidates(db)

    assert resolve_candidate(db, candidate.id, accept=False).status == "rejected"
    assert load_targets(db)[0].github_org is None
    assert propose_candidate(db, company, "github_org", "not-acme", 0.6, ["name"]) is False


def test_resolving_twice_or_resolving_an_unknown_candidate_fails(db: Database) -> None:
    company = db.get_or_create_company("Acme")
    propose_candidate(db, company, "huggingface_org", "acme-hf", 0.8, [])
    (candidate,) = list_candidates(db)
    resolve_candidate(db, candidate.id, accept=True)
    with pytest.raises(ValueError, match="already confirmed"):
        resolve_candidate(db, candidate.id, accept=False)
    with pytest.raises(ValueError, match="no candidate with id 999"):
        resolve_candidate(db, 999, accept=True)
    assert load_targets(db)[0].huggingface_org == "acme-hf"


# --------------------------------------------------------------------------------------
# Entity resolution scoring
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("Meridian Labs, Inc.", "meridian"),
        ("Meridian Inference Labs", "meridianinference"),
        ("The AI Company", "theaicompany"),  # only stopwords: fall back to all tokens
        ("  ACME-corp  ", "acme"),
        ("AI", "ai"),
        ("", ""),
    ],
)
def test_normalize_name(name: str, expected: str) -> None:
    assert normalize_name(name) == expected


def test_name_similarity_ranks_plausible_matches_above_unrelated_names() -> None:
    assert name_similarity("Meridian Labs", "meridian") == 1.0
    assert name_similarity("Meridian Inference Labs", "meridian-ai") == 0.9  # containment
    assert name_similarity("Meridian", "") == 0.0
    close = name_similarity("Meridian Systems", "Meridian Sistems")
    far = name_similarity("Meridian Systems", "Quokka Games")
    assert close > 0.85 > far
    assert name_similarity("ab", "abc") < 0.9  # too short for the containment shortcut


@pytest.mark.parametrize(
    ("value", "host"),
    [
        ("https://www.Meridian.ai/about", "meridian.ai"),
        ("meridian.ai", "meridian.ai"),
        ("http://blog.meridian.ai", "blog.meridian.ai"),
        ("", None),
        (None, None),
        ("   ", None),
    ],
)
def test_host_of(value: str | None, host: str | None) -> None:
    assert host_of(value) == host


def test_domains_match_allows_subdomains_but_not_lookalikes() -> None:
    assert domains_match("https://meridian.ai", "www.meridian.ai")
    assert domains_match("https://meridian.ai", "https://blog.meridian.ai")
    assert not domains_match("https://meridian.ai", "https://notmeridian.ai")
    assert not domains_match("https://meridian.ai", None)
    assert not domains_match(None, None)


def test_score_org_match_combines_name_and_website_evidence() -> None:
    strong = score_org_match(
        "Meridian Inference Labs",
        "https://meridian.ai",
        login="meridian-ai",
        display_name="Meridian Inference Labs",
        blog="https://www.meridian.ai",
    )
    assert strong.score == 1.0
    assert any("website matches" in reason for reason in strong.reasons)

    name_only = score_org_match(
        "Meridian", None, login="meridian", display_name=None, blog="https://other.io"
    )
    assert name_only.score == pytest.approx(0.6)
    assert len(name_only.reasons) == 1

    unrelated = score_org_match(
        "Meridian", "https://meridian.ai", login="quokka", display_name="Quokka", blog=None
    )
    assert unrelated.score < 0.3


def test_discover_github_orgs_scores_and_filters_search_results() -> None:
    async def scenario() -> tuple[list[tuple[str, float]], FakeWeb]:
        web = FakeWeb()
        web.route(
            "api.github.com",
            "/search/users",
            json_ok(
                {"items": [{"login": "meridian-ai"}, {"login": "fans"}, {"login": "gone"}, {}]}
            ),
        )
        web.route(
            "api.github.com",
            "/orgs/meridian-ai",
            json_ok({"name": "Meridian Inference Labs", "blog": "https://www.meridian.ai"}),
        )
        web.route("api.github.com", "/orgs/fans", json_ok({"name": "Quokka Fans", "blog": ""}))
        # /orgs/gone is not routed -> 404 -> skipped
        async with make_client(web) as client:
            found = await discover_github_orgs(
                client, "Meridian Inference Labs", "https://meridian.ai"
            )
        return [(c.external_id, c.score) for c in found], web

    found, web = asyncio.run(scenario())
    assert found == [("meridian-ai", 1.0)]
    query = web.calls("api.github.com", "/search/users")[0].url.params["q"]
    assert "type:org" in query
    assert "Meridian" in query


def test_discover_github_orgs_handles_empty_results() -> None:
    async def scenario() -> int:
        web = FakeWeb()
        web.route("api.github.com", "/search/users", json_ok({"total_count": 0, "items": []}))
        async with make_client(web) as client:
            return len(await discover_github_orgs(client, "Nobody", None))

    assert asyncio.run(scenario()) == 0
