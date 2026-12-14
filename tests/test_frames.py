"""Tests for the Polars adapters."""

import polars as pl
import pytest

from src.waterfall.engine import simulate_deal, stress_test_gross_margins
from src.waterfall.examples import EXAMPLE_DEAL_JSON
from src.waterfall.frames import (
    GROUP_ORDER,
    cap_table_frame,
    group_payout_frame,
    safe_conversion_frame,
    stress_frame,
    waterfall_frame,
)
from src.waterfall.models import DealSimulation, StressReport
from src.waterfall.schemas import DealInput, load_deal_json


def _deal() -> DealInput:
    return load_deal_json(EXAMPLE_DEAL_JSON)


def _simulation() -> DealSimulation:
    deal = _deal()
    return simulate_deal(deal.to_scenario(), deal.to_exit_assumptions())


def _report() -> StressReport:
    deal = _deal()
    economics = deal.to_unit_economics()
    assert economics is not None
    return stress_test_gross_margins(deal.to_scenario(), economics)


def test_cap_table_frame_shape_and_conservation() -> None:
    result = _simulation().series_a
    frame = cap_table_frame(result)
    assert frame.height == len(result.cap_table)
    assert frame["shares_post_round"].sum() == result.fully_diluted_post
    for column in ("pct_before_safes", "pct_pre_round", "pct_post_round"):
        assert frame[column].sum() == pytest.approx(1.0, abs=1e-9)
    assert frame["dilution_pp"].dtype == pl.Float64


def test_safe_conversion_frame_contains_every_safe_and_handles_uncapped() -> None:
    frame = safe_conversion_frame(_simulation().series_a)
    assert frame.height == 4
    assert frame["binding"].to_list() == ["cap", "cap", "cap", "discount"]
    assert frame["valuation_cap"].null_count() == 1
    assert frame["valuation_cap"].dtype == pl.Float64


def test_waterfall_frame_is_long_format_and_conserves_proceeds() -> None:
    simulation = _simulation()
    frame = waterfall_frame(simulation.waterfalls)
    holders = len(simulation.waterfalls[0].holder_payouts)
    assert frame.height == holders * len(simulation.waterfalls)
    per_exit = frame.group_by("exit_value").agg(
        pl.col("payout").sum().alias("paid"),
        pl.col("net_proceeds").first().alias("net"),
    )
    for row in per_exit.iter_rows(named=True):
        assert row["paid"] == pytest.approx(row["net"], rel=1e-9)
    founders = frame.filter(pl.col("group") == "founders")
    assert founders["moic"].null_count() == founders.height


def test_group_payout_frame_is_wide_with_moic_columns() -> None:
    simulation = _simulation()
    frame = group_payout_frame(simulation.waterfalls)
    assert frame.height == len(simulation.waterfalls)
    assert frame["exit_value"].to_list() == sorted(frame["exit_value"].to_list())
    groups = [group for group in GROUP_ORDER if group in frame.columns]
    assert {"founders", "pool", "safe", "series_a"} <= set(groups)
    assert {"moic_safe", "moic_series_a"} <= set(frame.columns)
    for row in frame.iter_rows(named=True):
        total = sum(row[group] for group in groups)
        assert total == pytest.approx(row["net_proceeds"], rel=1e-9)
    top = frame.filter(pl.col("exit_value") == frame["exit_value"].max()).to_dicts()[0]
    assert top["moic_series_a"] > 1.0


def test_stress_frame_orders_valuation_and_dilution_by_margin() -> None:
    frame = stress_frame(_report()).sort("gross_margin")
    assert frame.height == 4
    assert frame["note"].to_list() == [""] * 4
    assert frame["implied_pre_money"].to_list() == sorted(frame["implied_pre_money"].to_list())
    founders = frame["founders_post_ownership"].to_list()
    assert founders == sorted(founders)
    assert frame["founders_delta_vs_reference_pp"].to_list()[-1] == pytest.approx(0.0, abs=1e-9)
