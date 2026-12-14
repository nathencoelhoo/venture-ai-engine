"""Polars adapters: turn engine results into analysis-ready DataFrames.

The engine computes in ``Decimal``; these helpers convert to ``Float64`` at the analytics edge,
which is the right trade-off for tabulation, charting and DuckDB/Parquet export. Never feed these
floats back into the engine.
"""

from collections.abc import Sequence
from typing import Any

import polars as pl

from src.waterfall.models import (
    GROUP_ADVISORS,
    GROUP_EMPLOYEES,
    GROUP_FOUNDERS,
    GROUP_POOL,
    GROUP_SAFE,
    GROUP_SERIES_A,
    SeriesAResult,
    StressReport,
    WaterfallResult,
)

GROUP_ORDER: tuple[str, ...] = (
    GROUP_FOUNDERS,
    GROUP_EMPLOYEES,
    GROUP_ADVISORS,
    GROUP_POOL,
    GROUP_SAFE,
    GROUP_SERIES_A,
)

GROUP_LABELS: dict[str, str] = {
    GROUP_FOUNDERS: "Founders",
    GROUP_EMPLOYEES: "Employees",
    GROUP_ADVISORS: "Advisors",
    GROUP_POOL: "Option pool",
    GROUP_SAFE: "SAFE investors",
    GROUP_SERIES_A: "Series A",
}


def cap_table_frame(result: SeriesAResult) -> pl.DataFrame:
    """One row per holder/security with share counts and ownership at each stage."""
    rows = result.cap_table
    return pl.DataFrame(
        {
            "holder": [row.holder for row in rows],
            "security": [row.security for row in rows],
            "group": [row.group for row in rows],
            "shares_before_safes": [row.shares_before_safes for row in rows],
            "shares_pre_round": [row.shares_pre_round for row in rows],
            "shares_post_round": [row.shares_post_round for row in rows],
            "pct_before_safes": [float(row.pct_before_safes) for row in rows],
            "pct_pre_round": [float(row.pct_pre_round) for row in rows],
            "pct_post_round": [float(row.pct_post_round) for row in rows],
            "dilution_pp": [float(row.dilution_pp) for row in rows],
        }
    )


def safe_conversion_frame(result: SeriesAResult) -> pl.DataFrame:
    """One row per SAFE with its conversion mechanics."""
    items = result.safe_conversions
    return pl.DataFrame(
        {
            "holder": [item.holder for item in items],
            "investment": [float(item.investment) for item in items],
            "valuation_cap": [
                float(item.valuation_cap) if item.valuation_cap is not None else None
                for item in items
            ],
            "discount": [float(item.discount) for item in items],
            "binding": [item.binding for item in items],
            "conversion_price": [float(item.conversion_price) for item in items],
            "shares": [item.shares for item in items],
            "pre_round_ownership": [float(item.pre_round_ownership) for item in items],
            "post_round_ownership": [float(item.post_round_ownership) for item in items],
            "pro_rata_investment": [float(item.pro_rata_investment) for item in items],
        },
        schema_overrides={"valuation_cap": pl.Float64},
    )


def waterfall_frame(results: Sequence[WaterfallResult]) -> pl.DataFrame:
    """Long format: one row per (exit value, holder, class)."""
    data: dict[str, list[Any]] = {
        "exit_value": [],
        "net_proceeds": [],
        "common_price_per_share": [],
        "holder": [],
        "class_name": [],
        "group": [],
        "shares": [],
        "payout": [],
        "invested": [],
    }
    for result in results:
        for holder in result.holder_payouts:
            data["exit_value"].append(float(result.exit_value))
            data["net_proceeds"].append(float(result.net_proceeds))
            data["common_price_per_share"].append(float(result.common_price_per_share))
            data["holder"].append(holder.holder)
            data["class_name"].append(holder.class_name)
            data["group"].append(holder.group)
            data["shares"].append(holder.shares)
            data["payout"].append(float(holder.payout))
            data["invested"].append(float(holder.invested))
    frame = pl.DataFrame(
        data,
        schema={
            "exit_value": pl.Float64,
            "net_proceeds": pl.Float64,
            "common_price_per_share": pl.Float64,
            "holder": pl.String,
            "class_name": pl.String,
            "group": pl.String,
            "shares": pl.Int64,
            "payout": pl.Float64,
            "invested": pl.Float64,
        },
    )
    return frame.with_columns(
        pl.when(pl.col("invested") > 0)
        .then(pl.col("payout") / pl.col("invested"))
        .otherwise(None)
        .alias("moic"),
        (pl.col("payout") / pl.col("net_proceeds")).alias("pct_of_net"),
    )


def group_payout_frame(results: Sequence[WaterfallResult]) -> pl.DataFrame:
    """Wide format: one row per exit value, one payout column per holder group, plus MOICs."""
    long = waterfall_frame(results)
    if long.is_empty():
        return long
    wide = long.pivot(
        on="group",
        index="exit_value",
        values="payout",
        aggregate_function="sum",
    ).sort("exit_value")

    net = (
        long.select("exit_value", "net_proceeds", "common_price_per_share")
        .unique(subset=["exit_value"], keep="first", maintain_order=True)
        .sort("exit_value")
    )
    wide = net.join(wide, on="exit_value", how="left")

    exit_count = pl.col("exit_value").n_unique()
    invested = long.group_by("group").agg(pl.col("invested").sum() / exit_count)
    invested_by_group = {row["group"]: row["invested"] for row in invested.iter_rows(named=True)}
    extra: list[pl.Expr] = []
    for group in (GROUP_SAFE, GROUP_SERIES_A):
        if group in wide.columns and invested_by_group.get(group, 0.0) > 0:
            extra.append((pl.col(group) / invested_by_group[group]).alias(f"moic_{group}"))
    return wide.with_columns(extra) if extra else wide


def stress_frame(report: StressReport) -> pl.DataFrame:
    """One row per gross-margin scenario."""
    items = report.scenarios

    def optional(values: list[Any]) -> list[float | None]:
        return [float(value) if value is not None else None for value in values]

    return pl.DataFrame(
        {
            "gross_margin": [float(item.gross_margin) for item in items],
            "effective_gross_margin": [float(item.effective_gross_margin) for item in items],
            "cogs_per_revenue_dollar": [float(item.cogs_per_revenue_dollar) for item in items],
            "implied_arr_multiple": [float(item.implied_arr_multiple) for item in items],
            "implied_gross_profit_multiple": [
                float(item.implied_gross_profit_multiple) for item in items
            ],
            "implied_pre_money": [float(item.implied_pre_money) for item in items],
            "arr_required_for_reference_valuation": [
                float(item.arr_required_for_reference_valuation) for item in items
            ],
            "series_a_ownership": optional([item.series_a_ownership for item in items]),
            "safe_ownership": optional([item.safe_ownership for item in items]),
            "founders_post_ownership": optional([item.founders_post_ownership for item in items]),
            "founders_dilution_pp": optional([item.founders_dilution_pp for item in items]),
            "founders_delta_vs_reference_pp": optional(
                [item.founders_delta_vs_reference_pp for item in items]
            ),
            "note": [item.note for item in items],
        },
        schema_overrides={
            "series_a_ownership": pl.Float64,
            "safe_ownership": pl.Float64,
            "founders_post_ownership": pl.Float64,
            "founders_dilution_pp": pl.Float64,
            "founders_delta_vs_reference_pp": pl.Float64,
        },
    )
