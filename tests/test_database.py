"""Tests for DuckDB schema integrity, the migration manager and typed writes."""

from collections.abc import Iterator
from datetime import datetime
from decimal import Decimal
from pathlib import Path

import duckdb
import polars as pl
import pytest

from src.core.database import CORE_TABLES, MIGRATIONS, VIEWS, Database, Migration, MigrationError
from src.core.persistence import save_simulation
from src.waterfall.engine import price_series_a
from src.waterfall.examples import EXAMPLE_DEAL_JSON
from src.waterfall.schemas import load_deal_json


@pytest.fixture
def db() -> Iterator[Database]:
    database = Database(":memory:")
    database.migrate()
    yield database
    database.close()


def _company(db: Database, name: str = "Acme AI") -> int:
    return db.get_or_create_company(name, sector="ai_application", stage="seed")


# --------------------------------------------------------------------------------------
# Migration manager
# --------------------------------------------------------------------------------------


def test_fresh_database_applies_every_migration_in_order() -> None:
    with Database(":memory:") as database:
        assert database.schema_version() == 0
        assert database.migrate() == [m.version for m in MIGRATIONS]
        assert database.schema_version() == MIGRATIONS[-1].version


def test_migrate_is_idempotent(db: Database) -> None:
    assert db.migrate() == []
    assert db.migrate() == []
    assert [version for version, _, _ in db.applied_migrations()] == [m.version for m in MIGRATIONS]


def test_file_database_persists_across_connections(tmp_path: Path) -> None:
    path = tmp_path / "nested" / "venture.duckdb"
    with Database(path) as first:
        first.migrate()
        company_id = _company(first)
    assert path.exists()
    with Database(path) as second:
        assert second.migrate() == []
        assert second.schema_version() == MIGRATIONS[-1].version
        assert second.count("companies") == 1
        assert second.conn.execute("SELECT id FROM companies").fetchone() == (company_id,)


def test_modified_migration_is_detected_by_checksum(tmp_path: Path) -> None:
    path = tmp_path / "tamper.duckdb"
    with Database(path) as first:
        first.migrate()
    tampered = (
        Migration(1, MIGRATIONS[0].name, ("CREATE SEQUENCE IF NOT EXISTS seq_other START 1",)),
        *MIGRATIONS[1:],
    )
    with Database(path, migrations=tampered) as second, pytest.raises(
        MigrationError, match="checksum mismatch"
    ):
        second.migrate()


def test_database_newer_than_code_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "future.duckdb"
    future = (*MIGRATIONS, Migration(99, "future", ("CREATE TABLE future_table (x INTEGER)",)))
    with Database(path, migrations=future) as first:
        first.migrate()
    with Database(path) as second, pytest.raises(MigrationError, match="does not know"):
        second.migrate()


def test_failed_migration_rolls_back_every_statement() -> None:
    broken = Migration(
        1,
        "broken",
        ("CREATE TABLE t_ok (x INTEGER)", "SELECT * FROM table_that_does_not_exist"),
    )
    with Database(":memory:", migrations=(broken,)) as database:
        with pytest.raises(MigrationError, match="rolled back"):
            database.migrate()
        assert "t_ok" not in database.table_names()
        assert database.schema_version() == 0


def test_migration_versions_must_be_unique_and_ascending() -> None:
    migrations = (Migration(2, "b", ("SELECT 1",)), Migration(1, "a", ("SELECT 1",)))
    with pytest.raises(MigrationError, match="ascending"):
        Database(":memory:", migrations=migrations)


def test_migration_checksum_is_stable_and_content_sensitive() -> None:
    first = Migration(1, "x", ("SELECT 1",))
    assert first.checksum == Migration(1, "x", ("SELECT 1",)).checksum
    assert first.checksum != Migration(1, "x", ("SELECT 2",)).checksum


# --------------------------------------------------------------------------------------
# Schema integrity
# --------------------------------------------------------------------------------------


def test_all_core_tables_and_views_exist(db: Database) -> None:
    tables = set(db.table_names())
    assert set(CORE_TABLES) <= tables
    assert "schema_migrations" in tables
    assert set(VIEWS) <= set(db.table_names(include_views=True))
    assert not set(VIEWS) & tables


@pytest.mark.parametrize(
    ("table", "expected"),
    [
        ("companies", {"id", "name", "sector", "stage", "github_org", "huggingface_org"}),
        ("founders", {"id", "company_id", "full_name", "is_technical", "github_handle"}),
        ("signals", {"company_id", "signal_type", "source", "value", "unit", "observed_at"}),
        ("deals", {"company_id", "deal_type", "amount_usd", "valuation_cap_usd", "discount_rate"}),
        ("ic_memos", {"company_id", "deal_id", "version", "recommendation", "thesis_md"}),
    ],
)
def test_tables_have_expected_columns(db: Database, table: str, expected: set[str]) -> None:
    assert expected <= {name for name, _, _ in db.columns(table)}


def test_required_columns_are_not_nullable(db: Database) -> None:
    nullable = {name: is_nullable for name, _, is_nullable in db.columns("signals")}
    assert nullable["company_id"] is False
    assert nullable["signal_type"] is False
    assert nullable["value"] is False
    assert nullable["payload"] is True


def test_company_names_are_unique(db: Database) -> None:
    db.conn.execute("INSERT INTO companies (name) VALUES ('Dup Co')")
    with pytest.raises(duckdb.ConstraintException):
        db.conn.execute("INSERT INTO companies (name) VALUES ('Dup Co')")


def test_company_sector_and_stage_are_constrained(db: Database) -> None:
    with pytest.raises(duckdb.ConstraintException):
        db.conn.execute("INSERT INTO companies (name, sector) VALUES ('X', 'crypto')")
    with pytest.raises(duckdb.ConstraintException):
        db.conn.execute("INSERT INTO companies (name, stage) VALUES ('Y', 'ipo_2')")


def test_foreign_keys_are_enforced(db: Database) -> None:
    with pytest.raises(duckdb.ConstraintException):
        db.conn.execute("INSERT INTO founders (company_id, full_name) VALUES (999, 'Ghost')")
    with pytest.raises(duckdb.ConstraintException):
        db.insert_signal(
            999,
            signal_type="github_stars",
            source="github",
            value=1.0,
            unit="stars",
            observed_at=datetime(2026, 1, 1),
        )


def test_signal_type_and_source_are_constrained(db: Database) -> None:
    company_id = _company(db)
    with pytest.raises(duckdb.ConstraintException):
        db.insert_signal(
            company_id,
            signal_type="twitter_followers",
            source="github",
            value=1.0,
            unit="x",
            observed_at=datetime(2026, 1, 1),
        )
    with pytest.raises(duckdb.ConstraintException):
        db.insert_signal(
            company_id,
            signal_type="github_stars",
            source="twitter",
            value=1.0,
            unit="x",
            observed_at=datetime(2026, 1, 1),
        )


def _insert_form_d(db: Database, company_id: int) -> int:
    return db.insert_signal(
        company_id,
        signal_type="sec_form_d",
        source="sec_edgar",
        value=5_000_000.0,
        unit="usd",
        observed_at=datetime(2026, 3, 1, 12, 0),
        source_ref="0001234567-26-000001",
        payload={"accession_number": "0001234567-26-000001", "total_offering_amount": 5_000_000},
    )


def test_signal_ingestion_is_idempotent_per_source_reference(db: Database) -> None:
    company_id = _company(db)
    _insert_form_d(db, company_id)
    with pytest.raises(duckdb.ConstraintException):
        _insert_form_d(db, company_id)


def test_deal_type_specific_constraints(db: Database) -> None:
    company_id = _company(db)
    with pytest.raises(duckdb.ConstraintException):  # a SAFE has no price per share
        db.insert_deal(
            company_id,
            deal_type="safe",
            round_label="SAFE",
            amount_usd=Decimal(100_000),
            price_per_share=Decimal("1.5"),
        )
    with pytest.raises(duckdb.ConstraintException):  # a priced round needs its pricing fields
        db.insert_deal(
            company_id,
            deal_type="priced_round",
            round_label="Series A",
            amount_usd=Decimal(1_000_000),
        )
    with pytest.raises(duckdb.ConstraintException):  # discount must be < 100%
        db.insert_deal(
            company_id,
            deal_type="safe",
            round_label="SAFE",
            amount_usd=Decimal(100_000),
            discount_rate=Decimal(1),
        )
    with pytest.raises(duckdb.ConstraintException):  # amount must be positive
        db.insert_deal(company_id, deal_type="safe", round_label="SAFE", amount_usd=Decimal(0))


def test_ic_memo_versions_increment_per_company(db: Database) -> None:
    first = _company(db, "First Co")
    second = _company(db, "Second Co")
    ids = [
        db.insert_ic_memo(first, title="v1", recommendation="watch", thesis_md="a"),
        db.insert_ic_memo(first, title="v2", recommendation="invest", thesis_md="b"),
        db.insert_ic_memo(second, title="v1", recommendation="pass", thesis_md="c"),
    ]
    assert len(set(ids)) == 3
    frame = db.query_df("SELECT company_id, version FROM ic_memos ORDER BY id")
    assert frame.rows() == [(first, 1), (first, 2), (second, 1)]


def test_ic_memo_recommendation_and_uniqueness_are_constrained(db: Database) -> None:
    company_id = _company(db)
    with pytest.raises(duckdb.ConstraintException):
        db.insert_ic_memo(company_id, title="t", recommendation="maybe", thesis_md="x")
    db.insert_ic_memo(company_id, title="t", recommendation="watch", thesis_md="x")
    with pytest.raises(duckdb.ConstraintException):
        db.conn.execute(
            "INSERT INTO ic_memos (company_id, version, title, recommendation, thesis_md) "
            "VALUES (?, 1, 't', 'watch', 'x')",
            [company_id],
        )


# --------------------------------------------------------------------------------------
# Typed writes, views and Polars interop
# --------------------------------------------------------------------------------------


def test_get_or_create_company_is_idempotent(db: Database) -> None:
    assert _company(db) == _company(db)
    assert db.count("companies") == 1


def test_founders_and_json_payloads_round_trip(db: Database) -> None:
    company_id = _company(db)
    db.insert_founder(
        company_id,
        "Ada Lovelace",
        role="CEO",
        is_technical=True,
        github_handle="ada",
        prior_orgs=["DeepMind", "OpenAI"],
        equity_pct=Decimal("42.5"),
    )
    frame = db.query_df(
        "SELECT full_name, is_technical, prior_orgs, equity_pct FROM founders WHERE company_id = ?",
        [company_id],
    )
    row = frame.to_dicts()[0]
    assert row["full_name"] == "Ada Lovelace"
    assert row["is_technical"] is True
    assert '"DeepMind"' in row["prior_orgs"]
    assert Decimal(str(row["equity_pct"])) == Decimal("42.5")


def test_latest_signal_view_returns_newest_observation_per_type(db: Database) -> None:
    company_id = _company(db)
    for day, value in ((1, 10.0), (8, 25.0), (15, 40.0)):
        db.insert_signal(
            company_id,
            signal_type="github_stars_velocity",
            source="github",
            value=value,
            unit="stars/week",
            observed_at=datetime(2026, 2, day),
            window_days=7,
        )
    db.insert_signal(
        company_id,
        signal_type="hf_downloads",
        source="huggingface",
        value=1_000.0,
        unit="downloads/30d",
        observed_at=datetime(2026, 2, 1),
    )
    frame = db.query_df("SELECT signal_type, value FROM v_latest_signals ORDER BY signal_type")
    assert frame.rows() == [("github_stars_velocity", 40.0), ("hf_downloads", 1000.0)]


def test_funding_view_aggregates_safes_and_priced_rounds(db: Database) -> None:
    company_id = _company(db)
    db.insert_deal(company_id, deal_type="safe", round_label="S1", amount_usd=Decimal(500_000))
    db.insert_deal(company_id, deal_type="safe", round_label="S2", amount_usd=Decimal(250_000))
    db.insert_deal(
        company_id,
        deal_type="priced_round",
        round_label="Series A",
        amount_usd=Decimal(10_000_000),
        pre_money_usd=Decimal(40_000_000),
        post_money_usd=Decimal(50_000_000),
        price_per_share=Decimal("2.5"),
    )
    row = db.query_df("SELECT * FROM v_company_funding").to_dicts()[0]
    assert Decimal(str(row["safe_usd"])) == Decimal(750_000)
    assert Decimal(str(row["priced_usd"])) == Decimal(10_000_000)
    assert row["deal_count"] == 3


def test_query_df_returns_polars_with_named_columns_even_when_empty(db: Database) -> None:
    empty = db.query_df("SELECT id, name FROM companies")
    assert isinstance(empty, pl.DataFrame)
    assert empty.columns == ["id", "name"]
    assert empty.height == 0
    _company(db, "Filled Co")
    assert db.query_df("SELECT name FROM companies").to_series().to_list() == ["Filled Co"]


def test_count_rejects_unknown_tables(db: Database) -> None:
    with pytest.raises(ValueError, match="unknown table"):
        db.count("companies; DROP TABLE companies")


def test_transaction_rolls_back_on_error(db: Database) -> None:
    with pytest.raises(RuntimeError, match="boom"), db.transaction():
        _company(db, "Transient")
        raise RuntimeError("boom")
    assert db.count("companies") == 0


# --------------------------------------------------------------------------------------
# Persisting a simulation
# --------------------------------------------------------------------------------------


def test_save_simulation_writes_company_safes_and_series_a(db: Database) -> None:
    result = price_series_a(load_deal_json(EXAMPLE_DEAL_JSON).to_scenario())
    saved = save_simulation(db, result)

    assert db.count("companies") == 1
    assert len(saved.safe_deal_ids) == 4
    assert db.count("deals") == 5

    series_a = db.query_df(
        "SELECT price_per_share, pre_money_usd, post_money_usd, participation "
        "FROM deals WHERE id = ?",
        [saved.series_a_deal_id],
    ).to_dicts()[0]
    assert Decimal(str(series_a["price_per_share"])) == result.price_per_share
    assert Decimal(str(series_a["pre_money_usd"])) == result.pre_money
    assert Decimal(str(series_a["post_money_usd"])) == result.post_money
    assert series_a["participation"] == "none"

    funding = db.query_df("SELECT safe_usd, priced_usd FROM v_company_funding").to_dicts()[0]
    assert Decimal(str(funding["safe_usd"])) == Decimal(3_500_000)
    assert Decimal(str(funding["priced_usd"])) == Decimal(20_000_000)


def test_saving_twice_reuses_the_company(db: Database) -> None:
    result = price_series_a(load_deal_json(EXAMPLE_DEAL_JSON).to_scenario())
    first = save_simulation(db, result)
    second = save_simulation(db, result)
    assert first.company_id == second.company_id
    assert db.count("companies") == 1
    assert db.count("deals") == 10
