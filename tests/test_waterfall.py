"""Tests for SAFE conversion, Series A pricing, exit waterfalls and the AI margin stress test.

Correctness is established three ways: hand-derived closed-form cases, definitional invariants
taken straight from the YC post-money SAFE, and two independent re-implementations (a float
fixed-point solver for pricing and a brute-force equilibrium search for the waterfall).
"""

from dataclasses import replace
from decimal import Decimal
from itertools import combinations

import pytest

from src.waterfall.engine import (
    build_share_classes,
    implied_arr_multiple,
    margin_after_cost_shock,
    net_proceeds,
    price_series_a,
    run_waterfall,
    simulate_deal,
    stress_test_gross_margins,
    sweep_waterfall,
)
from src.waterfall.models import (
    DEFAULT_EXIT_VALUES,
    GROUP_FOUNDERS,
    GROUP_POOL,
    GROUP_SERIES_A,
    ZERO,
    CommonHolder,
    DealScenario,
    ExitAssumptions,
    HolderKind,
    HolderShares,
    InvalidDealError,
    Participation,
    PostMoneySafe,
    PreferredTerms,
    SeriesARound,
    ShareClass,
    ShareClassKind,
    UnitEconomics,
    WaterfallResult,
)


def dec(value: Decimal | str | int) -> Decimal:
    return Decimal(str(value))


def close(actual: Decimal, expected: Decimal | str | int, tol: str = "0.000001") -> bool:
    return abs(actual - dec(expected)) <= dec(tol)


def make_scenario(
    *,
    safes: tuple[PostMoneySafe, ...] = (),
    pre_money: str | int = 40_000_000,
    new_money: str | int = 10_000_000,
    pool_pct: str = "0.10",
    unissued: int = 0,
    founders: int = 10_000_000,
    terms: PreferredTerms | None = None,
    exercise_pro_rata: bool = True,
) -> DealScenario:
    return DealScenario(
        company="TestCo",
        common_holders=(CommonHolder("Founders", founders),),
        unissued_pool=unissued,
        safes=safes,
        series_a=SeriesARound(
            pre_money=dec(pre_money),
            new_money=dec(new_money),
            target_pool_pct=dec(pool_pct),
            terms=terms or PreferredTerms(),
            exercise_pro_rata=exercise_pro_rata,
        ),
    )


def safe(
    holder: str,
    investment: int,
    cap: int | None = None,
    discount: str = "0",
    pro_rata: bool = False,
) -> PostMoneySafe:
    return PostMoneySafe(
        holder=holder,
        investment=dec(investment),
        valuation_cap=dec(cap) if cap is not None else None,
        discount=dec(discount),
        pro_rata_right=pro_rata,
    )


# --------------------------------------------------------------------------------------
# SAFE conversion
# --------------------------------------------------------------------------------------


def test_hand_derived_single_safe_case() -> None:
    """$2M SAFE at $10M post-money cap; $30M pre, $10M raise, 10% pool. Derived by hand."""
    scenario = DealScenario(
        company="Hand",
        common_holders=(
            CommonHolder("Founders", 9_000_000),
            CommonHolder("ESOP", 500_000, HolderKind.EMPLOYEE),
        ),
        unissued_pool=500_000,
        safes=(safe("Angel", 2_000_000, 10_000_000),),
        series_a=SeriesARound(pre_money=dec(30_000_000), new_money=dec(10_000_000)),
    )
    result = price_series_a(scenario)
    conversion = result.safe_conversions[0]
    assert result.price_per_share == dec("2.166667")
    assert conversion.binding == "cap"
    assert conversion.shares == 2_500_000
    assert conversion.pre_round_ownership == dec("0.2")
    assert result.pool_top_up == 1_346_154
    assert close(result.group_pct_post(GROUP_SERIES_A), "0.25", "0.00001")


def test_single_safe_owns_investment_over_cap_before_series_a() -> None:
    result = price_series_a(make_scenario(safes=(safe("A", 1_000_000, 10_000_000),)))
    conversion = result.safe_conversions[0]
    assert abs(conversion.shares - 1_111_111) <= 1
    assert close(conversion.pre_round_ownership, "0.10", "0.0000001")
    assert conversion.binding == "cap"


def test_stacked_safes_dilute_founders_by_sum_of_cap_ratios() -> None:
    safes = (
        safe("A", 500_000, 5_000_000),
        safe("B", 1_000_000, 10_000_000),
        safe("C", 2_000_000, 20_000_000),
    )
    result = price_series_a(make_scenario(safes=safes, pre_money=60_000_000))
    founders_pre_round = result.group_pct_pre_round(GROUP_FOUNDERS)
    assert close(founders_pre_round, "0.70", "0.000001")
    for conversion, expected in zip(result.safe_conversions, ("0.1", "0.1", "0.1"), strict=True):
        assert close(conversion.pre_round_ownership, expected, "0.000001")


def test_post_money_safe_is_not_diluted_by_other_safes_but_by_series_a() -> None:
    first = safe("A", 1_000_000, 10_000_000)
    second = safe("B", 3_000_000, 15_000_000)
    result = price_series_a(make_scenario(safes=(first, second), pre_money=50_000_000))
    by_holder = {c.holder: c for c in result.safe_conversions}
    assert close(by_holder["A"].pre_round_ownership, "0.10", "0.000001")
    assert close(by_holder["B"].pre_round_ownership, "0.20", "0.000001")
    assert by_holder["A"].post_round_ownership < by_holder["A"].pre_round_ownership


def test_series_a_price_reproduces_headline_pre_money() -> None:
    safes = (safe("A", 750_000, 8_000_000), safe("B", 250_000, None, "0.2"))
    result = price_series_a(make_scenario(safes=safes, unissued=300_000, pre_money=25_000_000))
    pre_round_fully_diluted = result.company_capitalization_shares + result.pool_top_up
    implied_pre = result.price_per_share * Decimal(pre_round_fully_diluted)
    assert abs(implied_pre - result.pre_money) / result.pre_money < dec("0.00001")


def test_new_investors_own_new_money_over_post_money() -> None:
    result = price_series_a(
        make_scenario(safes=(safe("A", 2_000_000, 12_000_000),), exercise_pro_rata=False)
    )
    expected = result.new_money / result.post_money
    assert close(result.group_pct_post(GROUP_SERIES_A), expected, "1e-5")


def test_cap_binding_when_cap_price_is_below_discount_price() -> None:
    result = price_series_a(make_scenario(safes=(safe("A", 1_000_000, 8_000_000, "0.2"),)))
    conversion = result.safe_conversions[0]
    assert conversion.binding == "cap"
    assert conversion.cap_price is not None
    assert conversion.conversion_price == conversion.cap_price
    assert conversion.conversion_price < conversion.discount_price


def test_discount_binding_when_cap_is_far_above_valuation() -> None:
    result = price_series_a(make_scenario(safes=(safe("A", 1_000_000, 900_000_000, "0.2"),)))
    conversion = result.safe_conversions[0]
    assert conversion.binding == "discount"
    assert close(conversion.conversion_price, result.price_per_share * dec("0.8"), "0.000001")
    assert abs(conversion.shares - int(dec(1_000_000) / conversion.conversion_price)) <= 1


def test_uncapped_discount_only_safe() -> None:
    result = price_series_a(make_scenario(safes=(safe("A", 500_000, None, "0.2"),)))
    conversion = result.safe_conversions[0]
    assert conversion.cap_price is None
    assert conversion.binding == "discount"
    assert close(conversion.conversion_price, result.price_per_share * dec("0.8"), "0.000001")


def test_uncapped_no_discount_safe_converts_at_series_a_price() -> None:
    result = price_series_a(make_scenario(safes=(safe("A", 500_000),)))
    conversion = result.safe_conversions[0]
    assert conversion.binding == "standard"
    assert conversion.conversion_price == result.price_per_share


def test_cap_only_safe_never_converts_above_series_a_price() -> None:
    """If the Series A prices below the cap, the SAFE takes the (lower) Series A price."""
    scenario = make_scenario(safes=(safe("A", 1_000_000, 100_000_000),), pre_money=10_000_000)
    result = price_series_a(scenario)
    conversion = result.safe_conversions[0]
    assert conversion.binding == "standard"
    assert conversion.conversion_price == result.price_per_share


def test_mixed_regime_stack_satisfies_definitional_invariants() -> None:
    safes = (
        safe("Cap tight", 500_000, 5_000_000),
        safe("Cap and discount", 1_000_000, 30_000_000, "0.2"),
        safe("Discount only", 750_000, None, "0.15"),
        safe("Cap loose", 600_000, 400_000_000),
    )
    result = price_series_a(
        make_scenario(safes=safes, unissued=200_000, pre_money=45_000_000, pool_pct="0.12")
    )
    company_cap = Decimal(result.company_capitalization_shares)
    for conversion in result.safe_conversions:
        discount_price = result.price_per_share * (1 - conversion.discount)
        candidates = [discount_price]
        if conversion.valuation_cap is not None:
            candidates.append(conversion.valuation_cap / company_cap)
        best = min(candidates)
        assert abs(conversion.conversion_price - best) / best < dec("0.00001")
        spent = conversion.conversion_price * Decimal(conversion.shares)
        assert abs(spent - conversion.investment) < conversion.conversion_price


def _reference_price(scenario: DealScenario) -> float:
    """Independent damped fixed-point solver in floating point."""
    base = float(scenario.pre_safe_shares)
    unissued = float(scenario.unissued_pool)
    pre = float(scenario.series_a.pre_money)
    new = float(scenario.series_a.new_money)
    pool = float(scenario.series_a.target_pool_pct)
    price = pre / base
    for _ in range(5000):
        company_cap = base
        safe_shares = 0.0
        for _ in range(500):
            safe_shares = 0.0
            for item in scenario.safes:
                invested = float(item.investment)
                at_discount = invested / (price * (1.0 - float(item.discount)))
                at_cap = (
                    invested * company_cap / float(item.valuation_cap)
                    if item.valuation_cap is not None
                    else 0.0
                )
                safe_shares += max(at_discount, at_cap)
            company_cap = base + safe_shares
        top_up = max(0.0, pool * (pre + new) / price - unissued)
        updated = pre / (base + safe_shares + top_up)
        if abs(updated - price) < 1e-14 * price:
            return updated
        price = 0.5 * price + 0.5 * updated
    return price


@pytest.mark.parametrize(
    ("pre_money", "pool_pct", "unissued"),
    [
        (12_000_000, "0.10", 0),
        (45_000_000, "0.12", 200_000),
        (120_000_000, "0.15", 1_500_000),
        (30_000_000, "0.05", 4_000_000),
    ],
)
def test_closed_form_solver_matches_independent_fixed_point(
    pre_money: int, pool_pct: str, unissued: int
) -> None:
    safes = (
        safe("A", 500_000, 5_000_000),
        safe("B", 1_000_000, 30_000_000, "0.2"),
        safe("C", 750_000, None, "0.15"),
        safe("D", 600_000, 400_000_000),
        safe("E", 250_000),
    )
    scenario = make_scenario(
        safes=safes, pre_money=pre_money, pool_pct=pool_pct, unissued=unissued
    )
    expected = _reference_price(scenario)
    actual = float(price_series_a(scenario).price_per_share)
    assert abs(actual - expected) / expected < 2e-6


# --------------------------------------------------------------------------------------
# Option pool shuffle
# --------------------------------------------------------------------------------------


def test_option_pool_top_up_reaches_post_money_target() -> None:
    result = price_series_a(
        make_scenario(safes=(safe("A", 1_000_000, 10_000_000),), pool_pct="0.12", unissued=100_000)
    )
    assert result.pool_top_up > 0
    assert close(result.post_pool_pct, "0.12", "0.00001")


def test_option_pool_not_expanded_when_existing_pool_is_sufficient() -> None:
    result = price_series_a(
        make_scenario(founders=5_000_000, unissued=5_000_000, pool_pct="0.05", pre_money=20_000_000)
    )
    assert result.pool_top_up == 0
    assert result.post_pool_pct > dec("0.05")


def test_option_pool_shuffle_dilutes_existing_holders_not_new_money() -> None:
    no_pool = price_series_a(make_scenario(pool_pct="0"))
    with_pool = price_series_a(make_scenario(pool_pct="0.15"))
    assert with_pool.group_pct_post(GROUP_FOUNDERS) < no_pool.group_pct_post(GROUP_FOUNDERS)
    assert close(
        with_pool.group_pct_post(GROUP_SERIES_A), no_pool.group_pct_post(GROUP_SERIES_A), "0.00001"
    )
    assert with_pool.price_per_share < no_pool.price_per_share


def test_zero_pool_target_with_no_existing_pool_adds_no_shares() -> None:
    result = price_series_a(make_scenario(pool_pct="0"))
    assert result.pool_top_up == 0
    assert result.price_per_share == dec("4")  # $40M pre / 10M founder shares


# --------------------------------------------------------------------------------------
# Pro-rata and cap table integrity
# --------------------------------------------------------------------------------------


def test_pro_rata_allocation_equals_ownership_times_round() -> None:
    safes = (
        safe("Has right", 2_000_000, 10_000_000, pro_rata=True),
        safe("No right", 1_000_000, 10_000_000),
    )
    result = price_series_a(make_scenario(safes=safes, pre_money=40_000_000))
    pro_rata = [item for item in result.allocations if item.is_pro_rata]
    assert [item.holder for item in pro_rata] == ["Has right"]
    expected = result.safe_conversions[0].pre_round_ownership * result.new_money
    assert close(pro_rata[0].investment, expected, "0.01")
    invested = sum((item.investment for item in result.allocations), ZERO)
    assert close(invested, result.new_money, "0.01")
    assert result.allocations[0].holder == "Series A Lead"


def test_pro_rata_disabled_by_round_setting() -> None:
    safes = (safe("Has right", 2_000_000, 10_000_000, pro_rata=True),)
    result = price_series_a(make_scenario(safes=safes, exercise_pro_rata=False))
    assert [item.holder for item in result.allocations] == ["Series A Lead"]


def test_pro_rata_is_scaled_down_if_it_would_exceed_the_round() -> None:
    safes = tuple(safe(f"S{i}", 1_000_000, 4_000_000, pro_rata=True) for i in range(3))
    result = price_series_a(make_scenario(safes=safes, pre_money=60_000_000, new_money=1_000_000))
    total = sum((item.investment for item in result.allocations), ZERO)
    assert total <= result.new_money
    assert close(total, result.new_money, "1")


def test_cap_table_share_and_percentage_conservation() -> None:
    safes = (safe("A", 500_000, 6_000_000, pro_rata=True), safe("B", 400_000, None, "0.2"))
    result = price_series_a(make_scenario(safes=safes, unissued=250_000))
    assert sum(row.shares_post_round for row in result.cap_table) == result.fully_diluted_post
    table = result.cap_table
    assert sum(row.shares_pre_round for row in table) == result.company_capitalization_shares
    assert sum(row.shares_before_safes for row in table) == result.scenario.pre_safe_shares
    for attr in ("pct_before_safes", "pct_pre_round", "pct_post_round"):
        assert close(sum((getattr(row, attr) for row in result.cap_table), ZERO), 1, "1e-12")


def test_effective_post_money_is_within_rounding_of_headline() -> None:
    safes = (safe("A", 500_000, 6_000_000), safe("B", 400_000, None, "0.2"))
    result = price_series_a(make_scenario(safes=safes, unissued=250_000))
    assert abs(result.effective_post_money - result.post_money) / result.post_money < dec("0.0001")


def test_pricing_is_deterministic() -> None:
    scenario = make_scenario(safes=(safe("A", 500_000, 6_000_000, "0.1", True),))
    assert price_series_a(scenario) == price_series_a(scenario)


# --------------------------------------------------------------------------------------
# Validation
# --------------------------------------------------------------------------------------


def test_safe_cap_must_exceed_investment() -> None:
    with pytest.raises(InvalidDealError, match="cap must exceed"):
        safe("A", 1_000_000, 1_000_000)


def test_safe_discount_must_be_below_one() -> None:
    with pytest.raises(InvalidDealError, match="discount"):
        safe("A", 1_000_000, None, "1")


def test_aggregate_cap_ownership_must_stay_below_one() -> None:
    safes = (safe("A", 6_000_000, 10_000_000), safe("B", 5_000_000, 10_000_000))
    with pytest.raises(InvalidDealError, match="100%"):
        make_scenario(safes=safes)


def test_negative_or_zero_shares_rejected() -> None:
    with pytest.raises(InvalidDealError, match="positive share count"):
        CommonHolder("X", 0)


def test_pool_target_must_be_a_fraction() -> None:
    with pytest.raises(InvalidDealError, match="pool"):
        make_scenario(pool_pct="1")


def test_capped_participation_requires_cap() -> None:
    with pytest.raises(InvalidDealError, match="cap multiple"):
        PreferredTerms(participation=Participation.CAPPED)


def test_cap_multiple_rejected_without_capped_participation() -> None:
    with pytest.raises(InvalidDealError, match="only valid"):
        PreferredTerms(participation_cap_multiple=dec(3))


def test_infeasible_pre_money_raises_clear_error() -> None:
    safes = (safe("A", 5_000_000, 10_000_000),)
    with pytest.raises(InvalidDealError, match="no feasible Series A price"):
        price_series_a(make_scenario(safes=safes, pre_money=1_000_000, pool_pct="0.2"))


# --------------------------------------------------------------------------------------
# Waterfall: hand-derived cases
# --------------------------------------------------------------------------------------


def pref_class(
    name: str,
    shares: int,
    price: str,
    *,
    participation: Participation = Participation.NONE,
    multiple: str = "1",
    seniority: int = 1,
    cap_multiple: str | None = None,
) -> ShareClass:
    return ShareClass(
        name=name,
        kind=ShareClassKind.PREFERRED,
        holders=(HolderShares(name, shares, "investor"),),
        issue_price=dec(price),
        invested=dec(shares) * dec(price),
        terms=PreferredTerms(
            liquidation_multiple=dec(multiple),
            participation=participation,
            participation_cap_multiple=dec(cap_multiple) if cap_multiple is not None else None,
            seniority=seniority,
        ),
    )


def common_class(shares: int) -> ShareClass:
    return ShareClass(
        name="Common",
        kind=ShareClassKind.COMMON,
        holders=(HolderShares("Founders", shares, GROUP_FOUNDERS),),
    )


def payout(result: WaterfallResult, name: str) -> Decimal:
    return next(item.payout for item in result.class_payouts if item.class_name == name)


def group_payout(result: WaterfallResult, group: str) -> Decimal:
    return sum((h.payout for h in result.holder_payouts if h.group == group), ZERO)


@pytest.mark.parametrize(
    ("exit_value", "preferred", "common", "treatment"),
    [
        (1_000_000, "1000000", "0", "preference (partial)"),
        (2_000_000, "2000000", "0", "preference"),
        (6_000_000, "2000000", "4000000", "preference"),
        (10_000_000, "2000000", "8000000", "preference"),
        (20_000_000, "4000000", "16000000", "converted"),
    ],
)
def test_one_x_non_participating_converts_only_when_beneficial(
    exit_value: int, preferred: str, common: str, treatment: str
) -> None:
    classes = [common_class(4_000_000), pref_class("Series A", 1_000_000, "2")]
    result = run_waterfall(classes, dec(exit_value))
    assert close(payout(result, "Series A"), preferred)
    assert close(payout(result, "Common"), common)
    treatments = {item.class_name: item.treatment for item in result.class_payouts}
    assert treatments["Series A"] == treatment


def test_one_x_participating_gets_preference_plus_pro_rata_share() -> None:
    classes = [
        common_class(4_000_000),
        pref_class("Series A", 1_000_000, "2", participation=Participation.FULL),
    ]
    result = run_waterfall(classes, dec(20_000_000))
    # $2M preference, then $18M shared 1M : 4M => Series A gets 3.6M more.
    assert close(payout(result, "Series A"), "5600000")
    assert close(payout(result, "Common"), "14400000")


def test_capped_participation_hits_cap_then_converts() -> None:
    classes = [
        common_class(4_000_000),
        pref_class(
            "Series A",
            1_000_000,
            "2",
            participation=Participation.CAPPED,
            cap_multiple="3",
        ),
    ]
    # Cap = 3 * $2M = $6M. Participation phase: pref 2M + 1M * p, cap reached at p = 4 (E = 22M).
    assert close(payout(run_waterfall(classes, dec(12_000_000)), "Series A"), "4000000")
    capped = run_waterfall(classes, dec(26_000_000))
    assert close(payout(capped, "Series A"), "6000000")
    assert close(payout(capped, "Common"), "20000000")
    assert {i.class_name: i.treatment for i in capped.class_payouts}["Series A"] == "capped"
    converted = run_waterfall(classes, dec(40_000_000))  # as-converted 1/5 of 40M = 8M > cap
    assert close(payout(converted, "Series A"), "8000000")
    assert {i.class_name: i.treatment for i in converted.class_payouts}["Series A"] == "converted"


def test_liquidation_multiple_of_two_doubles_the_preference() -> None:
    classes = [common_class(9_000_000), pref_class("Series A", 1_000_000, "5", multiple="2")]
    result = run_waterfall(classes, dec(30_000_000))
    assert close(payout(result, "Series A"), "10000000")
    assert close(payout(result, "Common"), "20000000")


def test_senior_preference_is_paid_before_junior() -> None:
    classes = [
        common_class(10_000_000),
        pref_class("Series B", 1_000_000, "10", seniority=1),
        pref_class("Series A", 1_000_000, "5", seniority=2),
    ]
    low = run_waterfall(classes, dec(3_000_000))
    assert close(payout(low, "Series B"), "3000000")
    assert close(payout(low, "Series A"), "0")
    mid = run_waterfall(classes, dec(12_000_000))
    assert close(payout(mid, "Series B"), "10000000")
    assert close(payout(mid, "Series A"), "2000000")
    assert close(payout(mid, "Common"), "0")
    full = run_waterfall(classes, dec(15_000_000))
    assert close(payout(full, "Series A"), "5000000")
    assert close(payout(full, "Common"), "0")


def test_pari_passu_classes_share_shortfall_pro_rata_to_preference() -> None:
    classes = [
        common_class(10_000_000),
        pref_class("Series B", 1_000_000, "10", seniority=1),
        pref_class("Series A", 1_000_000, "5", seniority=1),
    ]
    result = run_waterfall(classes, dec(9_000_000))
    assert close(payout(result, "Series B"), "6000000")
    assert close(payout(result, "Series A"), "3000000")


def test_zero_proceeds_pay_nothing() -> None:
    classes = [common_class(1_000_000), pref_class("Series A", 1_000_000, "2")]
    result = run_waterfall(classes, dec(5), debt=dec(10))
    assert result.net_proceeds == ZERO
    assert all(item.payout == ZERO for item in result.class_payouts)


def test_debt_and_transaction_costs_reduce_proceeds() -> None:
    net = net_proceeds(dec(100_000_000), debt=dec(10_000_000), transaction_cost_pct=dec("0.02"))
    assert net == dec(88_000_000)
    with pytest.raises(InvalidDealError):
        net_proceeds(dec(1), transaction_cost_pct=dec(1))


def test_waterfall_requires_common_and_unique_class_names() -> None:
    with pytest.raises(InvalidDealError, match="common share"):
        run_waterfall([pref_class("A", 1, "1")], dec(10))
    with pytest.raises(InvalidDealError, match="unique"):
        run_waterfall([common_class(1), common_class(1)], dec(10))


# --------------------------------------------------------------------------------------
# Waterfall: independent brute-force equilibrium cross-check
# --------------------------------------------------------------------------------------


def _preference(share_class: ShareClass) -> Decimal:
    assert share_class.terms is not None
    multiple = share_class.terms.liquidation_multiple
    return Decimal(share_class.shares) * share_class.issue_price * multiple


def _subset_payouts(
    classes: list[ShareClass], net: Decimal, converting: frozenset[str]
) -> dict[str, Decimal]:
    preferred = [c for c in classes if c.kind is ShareClassKind.PREFERRED]
    paying = [c for c in preferred if c.name not in converting]
    paid = {c.name: ZERO for c in classes}
    remaining = net
    for rank in sorted({c.terms.seniority for c in paying if c.terms is not None}):
        members = [c for c in paying if c.terms is not None and c.terms.seniority == rank]
        total = sum((_preference(c) for c in members), ZERO)
        pay = min(remaining, total)
        for member in members:
            paid[member.name] = pay * _preference(member) / total
        remaining -= pay
    sharing = sum(c.shares for c in classes if c.kind is ShareClassKind.COMMON)
    for c in preferred:
        assert c.terms is not None
        if c.name in converting or c.terms.participation is Participation.FULL:
            sharing += c.shares
    per_share = remaining / Decimal(sharing)
    result: dict[str, Decimal] = {}
    for c in classes:
        shares_part = ZERO
        if c.kind is ShareClassKind.COMMON or c.name in converting:
            shares_part = Decimal(c.shares) * per_share
        elif c.terms is not None and c.terms.participation is Participation.FULL:
            shares_part = Decimal(c.shares) * per_share
        result[c.name] = paid[c.name] + shares_part
    return result


def _brute_force_equilibrium(classes: list[ShareClass], net: Decimal) -> dict[str, Decimal]:
    deciders = [
        c.name
        for c in classes
        if c.terms is not None and c.terms.participation is Participation.NONE
    ]
    tolerance = dec("0.000001")
    for size in range(len(deciders) + 1):
        for chosen in combinations(deciders, size):
            subset = frozenset(chosen)
            payouts = _subset_payouts(classes, net, subset)
            stable = True
            for name in deciders:
                alternative = subset ^ {name}
                other = _subset_payouts(classes, net, alternative)[name]
                if other > payouts[name] + tolerance:
                    stable = False
                    break
            if stable:
                return payouts
    raise AssertionError("no equilibrium found")


@pytest.mark.parametrize("net", [0, 1, 3, 5, 9, 11, 14, 17, 22, 30, 45, 70, 120, 400])
def test_breakpoint_solver_matches_brute_force_equilibrium(net: int) -> None:
    classes = [
        common_class(6_000_000),
        pref_class("Seed", 2_000_000, "0.5", seniority=2),
        pref_class("Series A", 3_000_000, "2", seniority=1),
        pref_class("Series B", 1_000_000, "5", participation=Participation.FULL, seniority=1),
        pref_class("Series C", 1_500_000, "8", multiple="2", seniority=1),
    ]
    proceeds = dec(net) * dec(1_000_000)
    expected = _brute_force_equilibrium(classes, proceeds)
    result = run_waterfall(classes, proceeds)
    for item in result.class_payouts:
        assert close(item.payout, expected[item.class_name], "0.0001"), (net, item.class_name)


@pytest.mark.parametrize("participation", list(Participation))
def test_payouts_conserve_proceeds_and_are_monotonic(participation: Participation) -> None:
    cap = "3" if participation is Participation.CAPPED else None
    classes = [
        common_class(5_000_000),
        pref_class("Seed", 2_000_000, "1", seniority=2),
        pref_class("Series A", 2_000_000, "4", participation=participation, cap_multiple=cap),
    ]
    previous: dict[str, Decimal] = {}
    for millions in range(0, 150, 3):
        result = run_waterfall(classes, dec(millions) * dec(1_000_000))
        assert close(result.total_distributed, result.net_proceeds, "0.000001")
        holders_total = sum((h.payout for h in result.holder_payouts), ZERO)
        assert close(holders_total, result.net_proceeds, "0.000001")
        current = {item.class_name: item.payout for item in result.class_payouts}
        for name, value in current.items():
            assert value >= previous.get(name, ZERO) - dec("0.000001")
        previous = current


# --------------------------------------------------------------------------------------
# End-to-end deal simulation
# --------------------------------------------------------------------------------------


def _example_scenario() -> DealScenario:
    return DealScenario(
        company="Example AI",
        common_holders=(
            CommonHolder("Founder A", 4_500_000),
            CommonHolder("Founder B", 3_500_000),
            CommonHolder("Granted options", 500_000, HolderKind.EMPLOYEE),
        ),
        unissued_pool=1_000_000,
        safes=(
            safe("Angels", 500_000, 8_000_000),
            safe("Seed Lead", 2_000_000, 15_000_000, pro_rata=True),
            safe("Compute Fund", 750_000, 20_000_000, "0.2", pro_rata=True),
            safe("Strategic", 250_000, None, "0.2"),
        ),
        series_a=SeriesARound(pre_money=dec(60_000_000), new_money=dec(20_000_000)),
    )


def test_end_to_end_sweep_conserves_value_across_ten_million_to_five_billion() -> None:
    assumptions = ExitAssumptions(transaction_cost_pct=dec("0.02"))
    simulation = simulate_deal(_example_scenario(), assumptions)
    assert [w.exit_value for w in simulation.waterfalls] == sorted(DEFAULT_EXIT_VALUES)
    for waterfall in simulation.waterfalls:
        assert close(waterfall.total_distributed, waterfall.net_proceeds, "0.000001")
        holders_total = sum((h.payout for h in waterfall.holder_payouts), ZERO)
        assert close(holders_total, waterfall.net_proceeds, "0.000001")


def test_low_exit_goes_entirely_to_the_preference_stack() -> None:
    simulation = simulate_deal(_example_scenario(), ExitAssumptions(exit_values=(dec(10_000_000),)))
    waterfall = simulation.waterfalls[0]
    assert group_payout(waterfall, GROUP_FOUNDERS) == ZERO
    assert waterfall.common_price_per_share == ZERO


def test_high_exit_converts_everyone_and_matches_fully_diluted_ownership() -> None:
    simulation = simulate_deal(
        _example_scenario(), ExitAssumptions(exit_values=(dec(5_000_000_000),))
    )
    waterfall = simulation.waterfalls[0]
    assert all(
        item.treatment in {"common", "converted"} for item in waterfall.class_payouts
    )
    result = simulation.series_a
    series_a_payout = group_payout(waterfall, GROUP_SERIES_A)
    expected_share = result.group_pct_post(GROUP_SERIES_A)
    assert close(series_a_payout / waterfall.net_proceeds, expected_share, "0.00001")
    pool_share = group_payout(waterfall, GROUP_POOL)
    assert close(pool_share / waterfall.net_proceeds, result.post_pool_pct, "0.00001")


def test_safe_shadow_preferred_preference_equals_cash_invested() -> None:
    simulation = simulate_deal(_example_scenario())
    safe_classes = [c for c in simulation.share_classes if c.name.startswith("SAFE Preferred")]
    assert len(safe_classes) == 4
    for share_class in safe_classes:
        assert share_class.terms is not None
        preference = _preference(share_class)
        assert abs(preference - share_class.invested) < share_class.issue_price


def test_unissued_pool_only_participates_to_the_granted_fraction() -> None:
    result = price_series_a(_example_scenario())
    full = build_share_classes(result, ExitAssumptions(pool_grant_fraction=dec(1)))
    half = build_share_classes(result, ExitAssumptions(pool_grant_fraction=dec("0.5")))
    none = build_share_classes(result, ExitAssumptions(pool_grant_fraction=dec(0)))
    assert full[0].shares > half[0].shares > none[0].shares
    assert none[0].shares == result.scenario.issued_shares


def test_series_a_moic_is_at_least_one_when_exit_covers_the_preference_stack() -> None:
    assumptions = ExitAssumptions(exit_values=(dec(500_000_000),))
    simulation = simulate_deal(_example_scenario(), assumptions)
    series_a = [h for h in simulation.waterfalls[0].holder_payouts if h.group == GROUP_SERIES_A]
    total_invested = sum((h.invested for h in series_a), ZERO)
    total_payout = sum((h.payout for h in series_a), ZERO)
    assert total_payout / total_invested >= 1
    assert all(h.moic is not None for h in series_a)


def test_participating_terms_flow_through_to_safe_and_series_a_classes() -> None:
    scenario = _example_scenario()
    scenario = replace(
        scenario,
        series_a=replace(
            scenario.series_a,
            terms=PreferredTerms(participation=Participation.FULL),
        ),
    )
    assumptions = ExitAssumptions(exit_values=(dec(200_000_000),))
    simulation = simulate_deal(scenario, assumptions)
    treatments = {c.class_name: c.treatment for c in simulation.waterfalls[0].class_payouts}
    assert treatments["Series A Preferred"] == "preference + participation"
    non_participating = simulate_deal(_example_scenario(), assumptions)
    founders_full = group_payout(simulation.waterfalls[0], GROUP_FOUNDERS)
    founders_non = group_payout(non_participating.waterfalls[0], GROUP_FOUNDERS)
    assert founders_full < founders_non


def test_sweep_returns_results_in_ascending_exit_order() -> None:
    classes = [common_class(1_000_000), pref_class("A", 1_000_000, "1")]
    results = sweep_waterfall(
        classes, ExitAssumptions(exit_values=(dec(50), dec(10), dec(30)))
    )
    assert [r.exit_value for r in results] == [dec(10), dec(30), dec(50)]


# --------------------------------------------------------------------------------------
# AI unit-economics stress test
# --------------------------------------------------------------------------------------


def make_unit_economics(
    *,
    arr: int = 3_000_000,
    gross_margins: tuple[Decimal, ...] = (Decimal("0.45"), Decimal("0.60"), Decimal("0.80")),
    margin_penalty_exponent: Decimal = Decimal(1),
    target_gross_margin: Decimal | None = None,
    margin_expansion_credit: Decimal = Decimal(0),
) -> UnitEconomics:
    return UnitEconomics(
        arr=dec(arr),
        reference_gross_margin=dec("0.80"),
        reference_arr_multiple=dec(20),
        gross_margins=gross_margins,
        margin_penalty_exponent=margin_penalty_exponent,
        target_gross_margin=target_gross_margin,
        margin_expansion_credit=margin_expansion_credit,
    )


def test_gross_profit_parity_multiples() -> None:
    economics = make_unit_economics()
    assert implied_arr_multiple(economics, dec("0.80")) == dec(20)
    assert close(implied_arr_multiple(economics, dec("0.45")), "11.25")
    for margin in ("0.45", "0.60", "0.80"):
        multiple = implied_arr_multiple(economics, dec(margin))
        assert close(multiple / dec(margin), "25", "0.000001")


def test_margin_penalty_exponent_compounds_the_haircut() -> None:
    economics = make_unit_economics(margin_penalty_exponent=dec("1.5"))
    # (0.45/0.80) ** 1.5 = 0.5625 * 0.75 = 0.421875 -> 20 * 0.421875 = 8.4375
    assert close(implied_arr_multiple(economics, dec("0.45")), "8.4375", "0.0001")


def test_margin_expansion_credit_blends_toward_target() -> None:
    economics = make_unit_economics(
        target_gross_margin=dec("0.80"), margin_expansion_credit=dec("0.5")
    )
    # effective margin = 0.45 + 0.5 * (0.80 - 0.45) = 0.625 -> multiple = 20 * 0.625 / 0.80
    assert close(implied_arr_multiple(economics, dec("0.45")), "15.625")


def test_margin_expansion_credit_requires_a_target() -> None:
    with pytest.raises(InvalidDealError, match="target gross margin"):
        make_unit_economics(margin_expansion_credit=dec("0.5"))


def test_inference_cost_shock_reduces_gross_margin() -> None:
    assert close(margin_after_cost_shock(dec("0.45"), dec("0.10")), "0.395")
    assert margin_after_cost_shock(dec("0.80"), dec(0)) == dec("0.80")
    assert close(margin_after_cost_shock(dec("0.80"), dec("-0.5")), "0.9")


def test_stress_report_prices_pre_money_from_arr_and_multiple() -> None:
    report = stress_test_gross_margins(_example_scenario(), make_unit_economics())
    assert report.reference_pre_money == dec(60_000_000)
    by_margin = {item.gross_margin: item for item in report.scenarios}
    assert close(by_margin[dec("0.45")].implied_pre_money, "33750000", "0.0001")
    assert by_margin[dec("0.80")].implied_pre_money == dec(60_000_000)
    required = by_margin[dec("0.45")].arr_required_for_reference_valuation
    assert close(required, "5333333.3333", "0.001")
    assert by_margin[dec("0.80")].founders_delta_vs_reference_pp is not None
    assert close(by_margin[dec("0.80")].founders_delta_vs_reference_pp or ZERO, "0", "0.0000001")


def test_lower_gross_margin_increases_series_a_and_founder_dilution() -> None:
    report = stress_test_gross_margins(_example_scenario(), make_unit_economics())
    ordered = sorted(report.scenarios, key=lambda item: item.gross_margin)
    assert all(item.result is not None for item in ordered)
    series_a = [item.series_a_ownership or ZERO for item in ordered]
    founders = [item.founders_post_ownership or ZERO for item in ordered]
    assert series_a == sorted(series_a, reverse=True)
    assert founders == sorted(founders)
    worst = ordered[0]
    assert worst.founders_delta_vs_reference_pp is not None
    assert worst.founders_delta_vs_reference_pp < ZERO
    expected_series_a = dec(20_000_000) / (worst.implied_pre_money + dec(20_000_000))
    assert close(worst.series_a_ownership or ZERO, expected_series_a, "0.00001")


def test_stress_report_marks_infeasible_valuations_instead_of_raising() -> None:
    scenario = _example_scenario()
    economics = make_unit_economics(arr=100_000, gross_margins=(dec("0.45"), dec("0.80")))
    report = stress_test_gross_margins(scenario, economics)
    for item in report.scenarios:
        assert item.result is None
        assert "no feasible Series A price" in item.note
        assert item.founders_post_ownership is None
