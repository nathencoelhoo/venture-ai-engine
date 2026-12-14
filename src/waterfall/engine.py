"""Deterministic VC cap table, SAFE conversion, exit waterfall and AI margin stress engine.

The derivations behind every formula in this module are in ``DESIGN.md`` (sections 3 to 5).

Precision policy: all money, prices and ratios are ``decimal.Decimal`` (28 significant digits);
share counts are integers and are rounded the way a law firm would round them: SAFE and Series A
shares are floored, the option pool top-up is rounded to the nearest share, and per-share prices
are rounded half-up to ``SeriesARound.price_decimals`` (default 6).

The engine is a pure function of its inputs: no I/O, no clocks, no randomness.
"""

from collections.abc import Sequence
from dataclasses import dataclass, replace
from decimal import ROUND_DOWN, ROUND_HALF_UP, Decimal

from src.waterfall.models import (
    GROUP_FOUNDERS,
    GROUP_POOL,
    GROUP_SAFE,
    GROUP_SERIES_A,
    ONE,
    ZERO,
    CapTableRow,
    ClassPayout,
    DealScenario,
    DealSimulation,
    ExitAssumptions,
    HolderKind,
    HolderPayout,
    HolderShares,
    InvalidDealError,
    MarginScenario,
    Participation,
    PostMoneySafe,
    SafeConversion,
    SeriesAAllocation,
    SeriesAResult,
    ShareClass,
    ShareClassKind,
    StressReport,
    UnitEconomics,
    WaterfallResult,
    group_for_kind,
)

_REL_EPS = Decimal("1E-12")
_CENT = Decimal("0.01")
_HUNDRED = Decimal(100)


# --------------------------------------------------------------------------------------
# Rounding helpers
# --------------------------------------------------------------------------------------


def _quantize(value: Decimal, decimals: int) -> Decimal:
    """Round half-up to ``decimals`` places."""
    return value.quantize(Decimal(1).scaleb(-decimals), rounding=ROUND_HALF_UP)


def _round_to_int(value: Decimal) -> int:
    return int(value.to_integral_value(rounding=ROUND_HALF_UP))


def _floor_to_int(value: Decimal) -> int:
    return int(value.to_integral_value(rounding=ROUND_DOWN))


def _share_pct(part: int, total: int) -> Decimal:
    return Decimal(part) / Decimal(total)


# --------------------------------------------------------------------------------------
# SAFE conversion and Series A pricing
# --------------------------------------------------------------------------------------


def _cap_of(safe: PostMoneySafe) -> Decimal:
    if safe.valuation_cap is None:
        raise InvalidDealError(f"SAFE for {safe.holder!r} has no valuation cap")
    return safe.valuation_cap


def _threshold(safe: PostMoneySafe) -> Decimal:
    return _cap_of(safe) / (ONE - safe.discount)


@dataclass(frozen=True, slots=True)
class _Pricing:
    """Exact (unrounded) solution of the coupled SAFE / pool / price system."""

    price: Decimal
    company_capitalization: Decimal
    cap_regime_count: int


def _solve_pricing(scenario: DealScenario) -> _Pricing:
    """Solve the Series A price and Company Capitalization in closed form.

    Each SAFE converts at min(cap price, discount price, Series A price). A SAFE uses its cap
    iff ``cap / (1 - discount) <= CC * price`` (CC = Company Capitalization), a single scalar
    shared by all SAFEs. Sorting capped SAFEs by that threshold means the set of SAFEs on their
    cap is a prefix of the sorted list, so only ``n + 1`` regimes need to be examined. For each
    regime the system is linear in the Series A price and is solved exactly (DESIGN.md 3.3).
    """
    series_a = scenario.series_a
    safes = scenario.safes
    pre_money = series_a.pre_money
    issued = Decimal(scenario.issued_shares)
    unissued = Decimal(scenario.unissued_pool)
    base = issued + unissued
    pool_value = series_a.target_pool_pct * (pre_money + series_a.new_money)

    def sort_key(index: int) -> tuple[Decimal, int]:
        return (_threshold(safes[index]), index)

    capped = sorted((i for i, s in enumerate(safes) if s.valuation_cap is not None), key=sort_key)
    uncapped = [i for i, s in enumerate(safes) if s.valuation_cap is None]

    for k in range(len(capped) + 1):
        cap_set = capped[:k]
        discount_set = capped[k:] + uncapped
        alpha = sum((safes[i].investment / _cap_of(safes[i]) for i in cap_set), ZERO)
        if alpha >= ONE:
            break
        beta = sum(
            (safes[i].investment / (ONE - safes[i].discount) for i in discount_set),
            ZERO,
        )
        one_minus_alpha = ONE - alpha

        price: Decimal | None = None

        # Case 1: the option pool must be topped up (top-up > 0).
        numerator = pre_money - pool_value - beta / one_minus_alpha
        if numerator > ZERO:
            candidate = numerator / (issued + alpha * base / one_minus_alpha)
            if pool_value / candidate - unissued >= ZERO:
                price = candidate

        # Case 2: the existing unissued pool already meets the target (top-up = 0).
        if price is None:
            numerator_b = one_minus_alpha * pre_money - beta
            if numerator_b <= ZERO:
                continue
            candidate = numerator_b / base
            if pool_value / candidate - unissued > _REL_EPS * (unissued + ONE):
                continue
            price = candidate

        company_cap = (base + beta / price) / one_minus_alpha
        valuation_at_price = company_cap * price
        lower_ok = k == 0 or _threshold(safes[capped[k - 1]]) <= valuation_at_price * (
            ONE + _REL_EPS
        )
        upper_ok = k == len(capped) or valuation_at_price <= _threshold(safes[capped[k]]) * (
            ONE + _REL_EPS
        )
        if lower_ok and upper_ok:
            return _Pricing(price=price, company_capitalization=company_cap, cap_regime_count=k)

    raise InvalidDealError(
        "no feasible Series A price: the pre-money valuation is too low to cover the "
        "converted SAFEs and the target option pool"
    )


@dataclass(frozen=True, slots=True)
class _SafeDraft:
    safe: PostMoneySafe
    cap_price: Decimal | None
    discount_price: Decimal
    conversion_price: Decimal
    binding: str
    shares: int


def price_series_a(scenario: DealScenario) -> SeriesAResult:
    """Convert every SAFE and price the Series A.

    Returns the Series A price per share, per-SAFE conversion terms, pro-rata allocations and the
    cap table at three points: before SAFEs, after SAFE conversion (Company Capitalization), and
    after the Series A including the option pool top-up.
    """
    series_a = scenario.series_a
    pricing = _solve_pricing(scenario)
    decimals = series_a.price_decimals
    price = _quantize(pricing.price, decimals)
    if price <= ZERO:
        raise InvalidDealError("Series A price rounds to zero; increase price_decimals")

    issued = scenario.issued_shares
    unissued = scenario.unissued_pool

    drafts: list[_SafeDraft] = []
    for safe in scenario.safes:
        discount_price = _quantize(price * (ONE - safe.discount), decimals)
        cap_price: Decimal | None = None
        if safe.valuation_cap is not None:
            cap_price = _quantize(safe.valuation_cap / pricing.company_capitalization, decimals)
        if cap_price is not None and cap_price < discount_price:
            conversion_price = cap_price
            binding = "cap"
        else:
            conversion_price = discount_price
            binding = "discount" if safe.discount > ZERO else "standard"
        if conversion_price <= ZERO:
            raise InvalidDealError(f"SAFE for {safe.holder!r} converts at a zero price")
        drafts.append(
            _SafeDraft(
                safe=safe,
                cap_price=cap_price,
                discount_price=discount_price,
                conversion_price=conversion_price,
                binding=binding,
                shares=_floor_to_int(safe.investment / conversion_price),
            )
        )

    company_cap_shares = issued + unissued + sum(draft.shares for draft in drafts)

    # Pro-rata rights (YC side letter): pro rata share = SAFE shares / Company Capitalization.
    included_pro_rata: dict[int, Decimal] = {}
    allocations: list[SeriesAAllocation] = []
    if series_a.exercise_pro_rata:
        desired = {
            index: Decimal(draft.shares) / Decimal(company_cap_shares) * series_a.new_money
            for index, draft in enumerate(drafts)
            if draft.safe.pro_rata_right
        }
        total_desired = sum(desired.values(), ZERO)
        scale = ONE if total_desired <= series_a.new_money else series_a.new_money / total_desired
        for index, amount in desired.items():
            dollars = (amount * scale).quantize(_CENT, rounding=ROUND_DOWN)
            shares = _floor_to_int(dollars / price)
            if shares > 0:
                included_pro_rata[index] = dollars
                allocations.append(
                    SeriesAAllocation(
                        holder=drafts[index].safe.holder,
                        investment=dollars,
                        shares=shares,
                        is_pro_rata=True,
                    )
                )

    lead_amount = series_a.new_money - sum(included_pro_rata.values(), ZERO)
    lead_shares = _floor_to_int(lead_amount / price)
    if lead_shares > 0:
        allocations.insert(
            0,
            SeriesAAllocation(
                holder=series_a.lead_name,
                investment=lead_amount,
                shares=lead_shares,
                is_pro_rata=False,
            ),
        )
    series_a_shares = sum(item.shares for item in allocations)

    target_value = series_a.target_pool_pct * (series_a.pre_money + series_a.new_money)
    pool_top_up = max(0, _round_to_int(target_value / price) - unissued)
    fully_diluted_post = company_cap_shares + pool_top_up + series_a_shares

    conversions = tuple(
        SafeConversion(
            holder=draft.safe.holder,
            investment=draft.safe.investment,
            valuation_cap=draft.safe.valuation_cap,
            discount=draft.safe.discount,
            cap_price=draft.cap_price,
            discount_price=draft.discount_price,
            conversion_price=draft.conversion_price,
            binding=draft.binding,
            shares=draft.shares,
            pre_round_ownership=_share_pct(draft.shares, company_cap_shares),
            post_round_ownership=_share_pct(draft.shares, fully_diluted_post),
            pro_rata_investment=included_pro_rata.get(index, ZERO),
        )
        for index, draft in enumerate(drafts)
    )

    cap_table = _build_cap_table(
        scenario=scenario,
        drafts=drafts,
        allocations=allocations,
        pool_top_up=pool_top_up,
        company_cap_shares=company_cap_shares,
        fully_diluted_post=fully_diluted_post,
    )

    return SeriesAResult(
        scenario=scenario,
        price_per_share=price,
        pre_money=series_a.pre_money,
        new_money=series_a.new_money,
        post_money=series_a.pre_money + series_a.new_money,
        effective_post_money=price * Decimal(fully_diluted_post),
        company_capitalization_shares=company_cap_shares,
        pool_top_up=pool_top_up,
        series_a_shares=series_a_shares,
        fully_diluted_post=fully_diluted_post,
        safe_conversions=conversions,
        allocations=tuple(allocations),
        cap_table=cap_table,
    )


def _build_cap_table(
    *,
    scenario: DealScenario,
    drafts: Sequence[_SafeDraft],
    allocations: Sequence[SeriesAAllocation],
    pool_top_up: int,
    company_cap_shares: int,
    fully_diluted_post: int,
) -> tuple[CapTableRow, ...]:
    before_total = scenario.pre_safe_shares

    def row(
        holder: str,
        security: str,
        group: str,
        before: int,
        pre_round: int,
        post: int,
    ) -> CapTableRow:
        return CapTableRow(
            holder=holder,
            security=security,
            group=group,
            shares_before_safes=before,
            shares_pre_round=pre_round,
            shares_post_round=post,
            pct_before_safes=_share_pct(before, before_total),
            pct_pre_round=_share_pct(pre_round, company_cap_shares),
            pct_post_round=_share_pct(post, fully_diluted_post),
        )

    rows: list[CapTableRow] = []
    for holder in scenario.common_holders:
        security = "Options (granted)" if holder.kind is HolderKind.EMPLOYEE else "Common"
        rows.append(
            row(
                holder.name,
                security,
                group_for_kind(holder.kind),
                holder.shares,
                holder.shares,
                holder.shares,
            )
        )
    rows.append(
        row(
            "Unissued option pool",
            "Option pool",
            GROUP_POOL,
            scenario.unissued_pool,
            scenario.unissued_pool,
            scenario.unissued_pool + pool_top_up,
        )
    )
    for draft in drafts:
        rows.append(
            row(draft.safe.holder, "SAFE Preferred", GROUP_SAFE, 0, draft.shares, draft.shares)
        )
    for allocation in allocations:
        label = "Series A Preferred (pro-rata)" if allocation.is_pro_rata else "Series A Preferred"
        rows.append(row(allocation.holder, label, GROUP_SERIES_A, 0, 0, allocation.shares))
    return tuple(rows)


# --------------------------------------------------------------------------------------
# Exit waterfall (breakpoint analysis)
# --------------------------------------------------------------------------------------


def build_share_classes(
    result: SeriesAResult,
    assumptions: ExitAssumptions | None = None,
) -> tuple[ShareClass, ...]:
    """Translate a solved Series A into waterfall share classes.

    * Common stock and granted options form one common class.
    * The granted fraction of the post-round option pool joins common (strike prices are ignored,
      the standard fully diluted simplification; DESIGN.md 4.1).
    * Each SAFE becomes its own shadow preferred class whose preference per share equals its
      conversion price, pari passu with (same terms as) the Series A.
    * Series A investors (lead plus pro-rata participants) form one preferred class.
    """
    assumptions = assumptions or ExitAssumptions()
    scenario = result.scenario
    terms = scenario.series_a.terms

    common_holders = [
        HolderShares(holder.name, holder.shares, group_for_kind(holder.kind))
        for holder in scenario.common_holders
    ]
    granted_pool = _floor_to_int(Decimal(result.post_pool_shares) * assumptions.pool_grant_fraction)
    if granted_pool > 0:
        pool_holder = HolderShares("Option pool (granted at exit)", granted_pool, GROUP_POOL)
        common_holders.append(pool_holder)

    classes: list[ShareClass] = [
        ShareClass(
            name="Common & Options",
            kind=ShareClassKind.COMMON,
            holders=tuple(common_holders),
        )
    ]
    for conversion in result.safe_conversions:
        if conversion.shares <= 0:
            continue
        classes.append(
            ShareClass(
                name=f"SAFE Preferred ({conversion.holder})",
                kind=ShareClassKind.PREFERRED,
                holders=(HolderShares(conversion.holder, conversion.shares, GROUP_SAFE),),
                issue_price=conversion.conversion_price,
                invested=conversion.investment,
                terms=terms,
            )
        )
    if result.allocations:
        classes.append(
            ShareClass(
                name="Series A Preferred",
                kind=ShareClassKind.PREFERRED,
                holders=tuple(
                    HolderShares(item.holder, item.shares, GROUP_SERIES_A)
                    for item in result.allocations
                ),
                issue_price=result.price_per_share,
                invested=sum((item.investment for item in result.allocations), ZERO),
                terms=terms,
            )
        )
    return tuple(classes)


@dataclass(frozen=True, slots=True)
class _Pref:
    """Numeric view of a preferred class used by the solver."""

    shares: Decimal
    preference: Decimal
    cap: Decimal
    participation: Participation
    seniority: int


def _to_pref(share_class: ShareClass) -> _Pref:
    terms = share_class.terms
    if terms is None:
        raise InvalidDealError(f"preferred class {share_class.name!r} requires terms")
    shares = Decimal(share_class.shares)
    original = shares * share_class.issue_price
    cap_multiple = terms.participation_cap_multiple
    return _Pref(
        shares=shares,
        preference=original * terms.liquidation_multiple,
        cap=original * cap_multiple if cap_multiple is not None else ZERO,
        participation=terms.participation,
        seniority=terms.seniority,
    )


def _pref_payout(pref: _Pref, price: Decimal) -> Decimal:
    """Total proceeds to one preferred class when the common price per share is ``price``."""
    as_converted = pref.shares * price
    if pref.participation is Participation.NONE:
        return max(pref.preference, as_converted)
    if pref.participation is Participation.FULL:
        return pref.preference + as_converted
    return max(min(pref.preference + as_converted, pref.cap), as_converted)


def _total_distributed(prefs: Sequence[_Pref], common_shares: Decimal, price: Decimal) -> Decimal:
    return common_shares * price + sum((_pref_payout(pref, price) for pref in prefs), ZERO)


def _breakpoints(prefs: Sequence[_Pref]) -> list[Decimal]:
    points = {ZERO}
    for pref in prefs:
        if pref.participation is Participation.NONE:
            points.add(pref.preference / pref.shares)
        elif pref.participation is Participation.CAPPED:
            points.add((pref.cap - pref.preference) / pref.shares)
            points.add(pref.cap / pref.shares)
    return sorted(points)


def _solve_common_price(prefs: Sequence[_Pref], common_shares: Decimal, net: Decimal) -> Decimal:
    """Find the common price per share p with total_distributed(p) == net (net >= pref stack).

    The total is continuous, piecewise linear and strictly increasing in p, so the solution is
    found exactly by locating the bracketing breakpoints and interpolating linearly.
    """
    points = _breakpoints(prefs)
    totals = [_total_distributed(prefs, common_shares, point) for point in points]
    index = max(i for i, total in enumerate(totals) if total <= net)
    if index == len(points) - 1:
        slope = _total_distributed(prefs, common_shares, points[-1] + ONE) - totals[-1]
        return points[-1] + (net - totals[-1]) / slope
    span = totals[index + 1] - totals[index]
    return points[index] + (net - totals[index]) * (points[index + 1] - points[index]) / span


def _distribute_shortfall(prefs: Sequence[_Pref], net: Decimal) -> list[Decimal]:
    """Pay liquidation preferences by seniority; equal ranks share pro rata to preference."""
    payouts = [ZERO] * len(prefs)
    remaining = net
    for rank in sorted({pref.seniority for pref in prefs}):
        members = [i for i, pref in enumerate(prefs) if pref.seniority == rank]
        rank_total = sum((prefs[i].preference for i in members), ZERO)
        paid = min(remaining, rank_total)
        if rank_total > ZERO:
            for i in members:
                payouts[i] = paid * prefs[i].preference / rank_total
        remaining -= paid
    return payouts


def _treatment(pref: _Pref, price: Decimal, payout: Decimal, shortfall: bool) -> str:
    if shortfall:
        if payout <= ZERO:
            return "wiped out"
        return "preference" if payout >= pref.preference else "preference (partial)"
    as_converted = pref.shares * price
    if pref.participation is Participation.NONE:
        return "converted" if as_converted > pref.preference else "preference"
    if pref.participation is Participation.FULL:
        return "preference + participation" if price > ZERO else "preference"
    if as_converted > pref.cap:
        return "converted"
    if pref.preference + as_converted >= pref.cap:
        return "capped"
    return "preference + participation" if price > ZERO else "preference"


def net_proceeds(
    exit_value: Decimal,
    *,
    debt: Decimal = ZERO,
    transaction_cost_pct: Decimal = ZERO,
) -> Decimal:
    """Equity proceeds after transaction costs and debt repayment (never negative)."""
    if exit_value < ZERO or debt < ZERO:
        raise InvalidDealError("exit value and debt must be >= 0")
    if not ZERO <= transaction_cost_pct < ONE:
        raise InvalidDealError("transaction cost must satisfy 0 <= pct < 1")
    return max(ZERO, exit_value * (ONE - transaction_cost_pct) - debt)


def run_waterfall(
    classes: Sequence[ShareClass],
    exit_value: Decimal,
    *,
    debt: Decimal = ZERO,
    transaction_cost_pct: Decimal = ZERO,
) -> WaterfallResult:
    """Distribute exit proceeds across common and preferred classes.

    Supports 1x or multiple liquidation preferences, non-participating, fully participating and
    capped participating preferred, seniority stacks (equal ranks are pari passu), and the
    optimal conversion decision of every non-participating or capped class. Conversion decisions
    are solved simultaneously via breakpoint analysis rather than by iteration, so the result is
    the unique equilibrium.
    """
    names = [share_class.name for share_class in classes]
    if len(set(names)) != len(names):
        raise InvalidDealError("share class names must be unique")
    net = net_proceeds(exit_value, debt=debt, transaction_cost_pct=transaction_cost_pct)

    common_classes = [c for c in classes if c.kind is ShareClassKind.COMMON]
    preferred_classes = [c for c in classes if c.kind is ShareClassKind.PREFERRED]
    common_shares = Decimal(sum(c.shares for c in common_classes))
    if common_shares <= ZERO:
        raise InvalidDealError("the waterfall requires at least one common share")

    prefs = [_to_pref(c) for c in preferred_classes]
    preference_stack = sum((pref.preference for pref in prefs), ZERO)
    shortfall = net <= preference_stack

    if shortfall:
        price = ZERO
        pref_payouts = _distribute_shortfall(prefs, net)
    else:
        price = _solve_common_price(prefs, common_shares, net)
        pref_payouts = [_pref_payout(pref, price) for pref in prefs]

    class_payouts: list[ClassPayout] = []
    holder_payouts: list[HolderPayout] = []
    pref_by_name = {
        c.name: (pref, payout)
        for c, pref, payout in zip(preferred_classes, prefs, pref_payouts, strict=True)
    }

    for share_class in classes:
        if share_class.kind is ShareClassKind.COMMON:
            payout = Decimal(share_class.shares) * price
            treatment = "common"
        else:
            pref, payout = pref_by_name[share_class.name]
            treatment = _treatment(pref, price, payout, shortfall)
        class_payouts.append(
            ClassPayout(
                class_name=share_class.name,
                kind=share_class.kind,
                payout=payout,
                treatment=treatment,
            )
        )
        class_shares = Decimal(share_class.shares)
        for holder in share_class.holders:
            weight = Decimal(holder.shares) / class_shares
            holder_payouts.append(
                HolderPayout(
                    holder=holder.holder,
                    class_name=share_class.name,
                    group=holder.group,
                    shares=holder.shares,
                    payout=payout * weight,
                    invested=share_class.invested * weight,
                )
            )

    return WaterfallResult(
        exit_value=exit_value,
        net_proceeds=net,
        common_price_per_share=price,
        class_payouts=tuple(class_payouts),
        holder_payouts=tuple(holder_payouts),
    )


def sweep_waterfall(
    classes: Sequence[ShareClass],
    assumptions: ExitAssumptions,
) -> tuple[WaterfallResult, ...]:
    """Run the waterfall at every exit value in ``assumptions``, in ascending order."""
    return tuple(
        run_waterfall(
            classes,
            exit_value,
            debt=assumptions.debt,
            transaction_cost_pct=assumptions.transaction_cost_pct,
        )
        for exit_value in sorted(assumptions.exit_values)
    )


def simulate_deal(
    scenario: DealScenario,
    assumptions: ExitAssumptions | None = None,
) -> DealSimulation:
    """Convert SAFEs, price the Series A and run the exit waterfall sweep."""
    assumptions = assumptions or ExitAssumptions()
    result = price_series_a(scenario)
    classes = build_share_classes(result, assumptions)
    return DealSimulation(
        series_a=result,
        share_classes=classes,
        waterfalls=sweep_waterfall(classes, assumptions),
    )


# --------------------------------------------------------------------------------------
# AI unit-economics stress tester
# --------------------------------------------------------------------------------------


def effective_gross_margin(unit_economics: UnitEconomics, gross_margin: Decimal) -> Decimal:
    """Blend the current margin toward the target by ``margin_expansion_credit``."""
    target = unit_economics.target_gross_margin
    if target is None:
        return gross_margin
    return gross_margin + unit_economics.margin_expansion_credit * (target - gross_margin)


def implied_arr_multiple(unit_economics: UnitEconomics, gross_margin: Decimal) -> Decimal:
    """EV/ARR multiple implied by a gross margin.

    multiple(g) = reference_multiple * (g_eff / reference_margin) ** exponent

    With exponent 1 this prices on gross-profit parity: EV / gross profit stays constant, so an
    AI company at 45% margin earns 45/80 of the multiple of a software company at 80%.
    """
    margin = effective_gross_margin(unit_economics, gross_margin)
    if margin <= ZERO:
        raise InvalidDealError("effective gross margin must be > 0 to imply an ARR multiple")
    ratio = margin / unit_economics.reference_gross_margin
    exponent = unit_economics.margin_penalty_exponent
    scaled = ratio if exponent == ONE else ratio**exponent
    return unit_economics.reference_arr_multiple * scaled


def margin_after_cost_shock(gross_margin: Decimal, cogs_increase_pct: Decimal) -> Decimal:
    """Gross margin after inference/GPU cost per revenue dollar rises by ``cogs_increase_pct``.

    Example: 45% margin and a +10% compute cost shock gives 1 - 0.55 * 1.10 = 39.5%.
    """
    if cogs_increase_pct <= -ONE:
        raise InvalidDealError("COGS change must be greater than -100%")
    return ONE - (ONE - gross_margin) * (ONE + cogs_increase_pct)


def stress_test_gross_margins(
    scenario: DealScenario,
    unit_economics: UnitEconomics,
) -> StressReport:
    """Re-price the Series A at each gross margin and measure dilution sensitivity.

    For every margin the pre-money valuation is ARR times the implied multiple. The new-money
    amount, SAFEs, pool target and all terms from ``scenario`` are held constant, so changes in
    founder ownership are caused purely by the valuation re-rating.
    """
    reference_pre = unit_economics.arr * unit_economics.reference_arr_multiple
    reference_result = _try_price(scenario, reference_pre)[0]
    reference_founders = (
        reference_result.group_pct_post(GROUP_FOUNDERS) if reference_result is not None else None
    )

    scenarios: list[MarginScenario] = []
    for margin in unit_economics.gross_margins:
        effective = effective_gross_margin(unit_economics, margin)
        multiple = implied_arr_multiple(unit_economics, margin)
        pre_money = unit_economics.arr * multiple
        result, note = _try_price(scenario, pre_money)

        series_a_ownership: Decimal | None = None
        safe_ownership: Decimal | None = None
        founders_post: Decimal | None = None
        founders_dilution: Decimal | None = None
        founders_delta: Decimal | None = None
        if result is not None:
            series_a_ownership = result.group_pct_post(GROUP_SERIES_A)
            safe_ownership = result.group_pct_post(GROUP_SAFE)
            founders_post = result.group_pct_post(GROUP_FOUNDERS)
            founders_dilution = (founders_post - result.group_pct_pre_round(GROUP_FOUNDERS)) * (
                _HUNDRED
            )
            if reference_founders is not None:
                founders_delta = (founders_post - reference_founders) * _HUNDRED

        scenarios.append(
            MarginScenario(
                gross_margin=margin,
                effective_gross_margin=effective,
                cogs_per_revenue_dollar=ONE - margin,
                implied_arr_multiple=multiple,
                implied_gross_profit_multiple=multiple / effective,
                implied_pre_money=pre_money,
                arr_required_for_reference_valuation=reference_pre / multiple,
                result=result,
                note=note,
                series_a_ownership=series_a_ownership,
                safe_ownership=safe_ownership,
                founders_post_ownership=founders_post,
                founders_dilution_pp=founders_dilution,
                founders_delta_vs_reference_pp=founders_delta,
            )
        )

    return StressReport(
        unit_economics=unit_economics,
        reference_pre_money=reference_pre,
        reference_result=reference_result,
        scenarios=tuple(scenarios),
    )


def _try_price(scenario: DealScenario, pre_money: Decimal) -> tuple[SeriesAResult | None, str]:
    try:
        candidate = replace(scenario, series_a=replace(scenario.series_a, pre_money=pre_money))
        return price_series_a(candidate), ""
    except InvalidDealError as error:
        return None, str(error)
