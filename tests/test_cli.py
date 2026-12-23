"""End-to-end tests for the ``venture-ai`` CLI."""

import json
from collections.abc import Callable
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest
from rich.console import Console
from typer.testing import CliRunner

from src import cli
from src.core.database import CORE_TABLES, MIGRATIONS, RADAR_TABLES, Database
from src.waterfall.examples import EXAMPLE_DEAL_JSON

runner = CliRunner()


@pytest.fixture(autouse=True)
def wide_console(monkeypatch: pytest.MonkeyPatch) -> None:
    """Render at a fixed wide width so tables never wrap and assertions stay stable."""
    monkeypatch.setattr(cli, "console", Console(width=240, color_system=None))


def write_deal(tmp_path: Path, mutate: Callable[[dict[str, Any]], None] | None = None) -> Path:
    raw: dict[str, Any] = json.loads(EXAMPLE_DEAL_JSON)
    if mutate is not None:
        mutate(raw)
    path = tmp_path / "deal.json"
    path.write_text(json.dumps(raw), encoding="utf-8")
    return path


# --------------------------------------------------------------------------------------
# Formatting helpers
# --------------------------------------------------------------------------------------


def test_money_and_percent_formatting() -> None:
    assert cli.compact_usd(1_500_000_000) == "$1.50B"
    assert cli.compact_usd(Decimal(2_500_000)) == "$2.50M"
    assert cli.compact_usd(12_300) == "$12.3K"
    assert cli.compact_usd(950) == "$950"
    assert cli.usd(Decimal("1234567.89")) == "$1,234,568"
    assert cli.pct(Decimal("0.1234")) == "12.34%"
    assert cli.pct(Decimal("0.2"), 0) == "20%"
    assert cli.signed_pp(-1.234) == "-1.23 pp"
    assert cli.signed_pp(Decimal("0.5")) == "+0.50 pp"
    assert cli.multiple(None) == "-"
    assert cli.multiple(Decimal("3.456")) == "3.46x"


# --------------------------------------------------------------------------------------
# init-db
# --------------------------------------------------------------------------------------


def test_version_flag() -> None:
    result = runner.invoke(cli.app, ["--version"])
    assert result.exit_code == 0
    assert "venture-ai" in result.output


def test_no_arguments_shows_help() -> None:
    result = runner.invoke(cli.app, [])
    assert "init-db" in result.output
    assert "simulate-deal" in result.output
    assert "stress-test" in result.output


def test_init_db_creates_schema_and_is_idempotent(tmp_path: Path) -> None:
    db_path = tmp_path / "data" / "venture.duckdb"
    first = runner.invoke(cli.app, ["init-db", "--db-path", str(db_path)])
    assert first.exit_code == 0, first.output
    assert db_path.exists()
    for table in (*CORE_TABLES, *RADAR_TABLES):
        assert table in first.output
    versions = ", ".join(str(migration.version) for migration in MIGRATIONS)
    assert f"applied migration(s): {versions}" in first.output

    second = runner.invoke(cli.app, ["init-db", "--db-path", str(db_path)])
    assert second.exit_code == 0, second.output
    assert "already up to date" in second.output

    with Database(db_path) as db:
        assert db.schema_version() == MIGRATIONS[-1].version


# --------------------------------------------------------------------------------------
# simulate-deal
# --------------------------------------------------------------------------------------


def test_simulate_deal_example_prints_every_section() -> None:
    result = runner.invoke(cli.app, ["simulate-deal", "--example"])
    assert result.exit_code == 0, result.output
    for expected in (
        "Meridian Inference Labs",
        "Series A pricing",
        "SAFE conversion at the Series A",
        "Cap table dilution",
        "Ownership by group",
        "Exit waterfall - payouts by holder group",
        "Per-holder payouts at a $500.00M exit",
        "AI unit-economics stress test",
        "Series A MOIC",
        "$4.529103",
    ):
        assert expected in result.output, expected


def test_simulate_deal_from_file_matches_bundled_example(tmp_path: Path) -> None:
    path = write_deal(tmp_path)
    from_file = runner.invoke(cli.app, ["simulate-deal", "--input", str(path)])
    bundled = runner.invoke(cli.app, ["simulate-deal", "--example"])
    assert from_file.exit_code == 0, from_file.output
    assert from_file.output == bundled.output


def test_detail_exit_option_selects_the_per_holder_exit() -> None:
    result = runner.invoke(cli.app, ["simulate-deal", "--example", "--detail-exit", "1000000000"])
    assert result.exit_code == 0, result.output
    assert "Per-holder payouts at a $1.00B exit" in result.output


def test_simulate_deal_requires_exactly_one_source(tmp_path: Path) -> None:
    neither = runner.invoke(cli.app, ["simulate-deal"])
    assert neither.exit_code == 2
    both = runner.invoke(
        cli.app, ["simulate-deal", "--example", "--input", str(write_deal(tmp_path))]
    )
    assert both.exit_code == 2


def test_simulate_deal_reports_schema_errors_with_field_paths(tmp_path: Path) -> None:
    def break_it(raw: dict[str, Any]) -> None:
        raw["safes"][0]["investment"] = -5

    path = write_deal(tmp_path, break_it)
    result = runner.invoke(cli.app, ["simulate-deal", "--input", str(path)])
    assert result.exit_code == 1
    assert "Invalid deal file" in result.output
    assert "safes.0.investment" in result.output


def test_simulate_deal_reports_infeasible_economics(tmp_path: Path) -> None:
    def squeeze(raw: dict[str, Any]) -> None:
        raw["series_a"]["pre_money"] = 1_000_000

    path = write_deal(tmp_path, squeeze)
    result = runner.invoke(cli.app, ["simulate-deal", "--input", str(path)])
    assert result.exit_code == 1
    assert "no feasible Series A price" in result.output


def test_simulate_deal_without_unit_economics_skips_the_stress_table(tmp_path: Path) -> None:
    def drop(raw: dict[str, Any]) -> None:
        del raw["unit_economics"]

    path = write_deal(tmp_path, drop)
    result = runner.invoke(cli.app, ["simulate-deal", "--input", str(path)])
    assert result.exit_code == 0, result.output
    assert "AI unit-economics stress test" not in result.output
    assert "Exit waterfall" in result.output


def test_simulate_deal_save_persists_to_duckdb(tmp_path: Path) -> None:
    db_path = tmp_path / "saved.duckdb"
    result = runner.invoke(
        cli.app, ["simulate-deal", "--example", "--save", "--db-path", str(db_path)]
    )
    assert result.exit_code == 0, result.output
    assert "Saved" in result.output
    with Database(db_path) as db:
        assert db.count("companies") == 1
        assert db.count("deals") == 5


# --------------------------------------------------------------------------------------
# stress-test
# --------------------------------------------------------------------------------------


def test_stress_test_example() -> None:
    result = runner.invoke(cli.app, ["stress-test", "--example"])
    assert result.exit_code == 0, result.output
    assert "AI unit-economics stress test" in result.output
    assert "EV / ARR" in result.output
    assert "45%" in result.output
    assert "80%" in result.output


def test_stress_test_requires_unit_economics(tmp_path: Path) -> None:
    def drop(raw: dict[str, Any]) -> None:
        del raw["unit_economics"]

    path = write_deal(tmp_path, drop)
    result = runner.invoke(cli.app, ["stress-test", "--input", str(path)])
    assert result.exit_code == 1
    assert "unit_economics" in result.output
