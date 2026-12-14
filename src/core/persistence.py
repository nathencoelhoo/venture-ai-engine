"""Persist a solved Series A (SAFEs plus the priced round) into the ``deals`` table."""

from dataclasses import dataclass
from typing import Any

from src.core.database import Database
from src.waterfall.models import SeriesAResult


@dataclass(frozen=True, slots=True)
class SavedSimulation:
    """Identifiers of the rows written by :func:`save_simulation`."""

    company_id: int
    safe_deal_ids: tuple[int, ...]
    series_a_deal_id: int


def save_simulation(db: Database, result: SeriesAResult) -> SavedSimulation:
    """Write the company, one ``safe`` deal per SAFE and one ``priced_round`` deal, atomically."""
    scenario = result.scenario
    series_a = scenario.series_a
    terms = series_a.terms

    with db.transaction():
        company_id = db.get_or_create_company(scenario.company, stage="seed")

        safe_ids: list[int] = []
        for safe, conversion in zip(scenario.safes, result.safe_conversions, strict=True):
            safe_ids.append(
                db.insert_deal(
                    company_id,
                    deal_type="safe",
                    round_label=f"Post-money SAFE - {conversion.holder}",
                    amount_usd=conversion.investment,
                    investor_name=conversion.holder,
                    valuation_cap_usd=conversion.valuation_cap,
                    discount_rate=conversion.discount,
                    pro_rata_right=safe.pro_rata_right,
                    terms={
                        "binding": conversion.binding,
                        "conversion_price": str(conversion.conversion_price),
                        "shares": conversion.shares,
                        "pre_round_ownership": str(conversion.pre_round_ownership),
                        "post_round_ownership": str(conversion.post_round_ownership),
                        "pro_rata_investment": str(conversion.pro_rata_investment),
                    },
                )
            )

        allocations: list[dict[str, Any]] = [
            {
                "holder": item.holder,
                "investment": str(item.investment),
                "shares": item.shares,
                "is_pro_rata": item.is_pro_rata,
            }
            for item in result.allocations
        ]
        series_a_id = db.insert_deal(
            company_id,
            deal_type="priced_round",
            round_label="Series A",
            amount_usd=result.new_money,
            investor_name=series_a.lead_name,
            pre_money_usd=result.pre_money,
            post_money_usd=result.post_money,
            price_per_share=result.price_per_share,
            liquidation_multiple=terms.liquidation_multiple,
            participation=terms.participation.value,
            option_pool_target_pct=series_a.target_pool_pct,
            terms={
                "seniority": terms.seniority,
                "participation_cap_multiple": (
                    str(terms.participation_cap_multiple)
                    if terms.participation_cap_multiple is not None
                    else None
                ),
                "pool_top_up_shares": result.pool_top_up,
                "fully_diluted_post_shares": result.fully_diluted_post,
                "company_capitalization_shares": result.company_capitalization_shares,
                "allocations": allocations,
            },
        )

    return SavedSimulation(
        company_id=company_id,
        safe_deal_ids=tuple(safe_ids),
        series_a_deal_id=series_a_id,
    )
