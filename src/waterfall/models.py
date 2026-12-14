"""Immutable domain models for the deal and waterfall engine.

Only the standard library is used in this module so the financial core stays dependency-free
and auditable. Boundary validation (JSON files, CLI input) lives in ``src.waterfall.schemas``.

Conventions
-----------
* Money, prices and ratios are ``decimal.Decimal``; share counts are ``int``.
* Percentages are stored as fractions (``0.20`` means 20%).
* Every dataclass is frozen, so results are hashable, comparable and safe to share.
"""

from dataclasses import dataclass, field
from decimal import Decimal
from enum import StrEnum

ZERO = Decimal(0)
ONE = Decimal(1)

DEFAULT_EXIT_VALUES: tuple[Decimal, ...] = tuple(
    Decimal(value)
    for value in (
        10_000_000,
        25_000_000,
        50_000_000,
        100_000_000,
        250_000_000,
        500_000_000,
        750_000_000,
        1_000_000_000,
        2_000_000_000,
        3_000_000_000,
        5_000_000_000,
    )
)

GROUP_FOUNDERS = "founders"
GROUP_EMPLOYEES = "employees"
GROUP_ADVISORS = "advisors"
GROUP_POOL = "pool"
GROUP_SAFE = "safe"
GROUP_SERIES_A = "series_a"


class InvalidDealError(ValueError):
    """Raised when a deal, cap table or waterfall specification is not economically valid."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise InvalidDealError(message)


class HolderKind(StrEnum):
    """Who holds a block of pre-round common equity."""

    FOUNDER = "founder"
    EMPLOYEE = "employee"
    ADVISOR = "advisor"


class Participation(StrEnum):
    """How a preferred class shares in proceeds beyond its liquidation preference."""

    NONE = "none"
    FULL = "full"
    CAPPED = "capped"


class ShareClassKind(StrEnum):
    COMMON = "common"
    PREFERRED = "preferred"


def group_for_kind(kind: HolderKind) -> str:
    """Map a holder kind to its reporting group."""
    if kind is HolderKind.FOUNDER:
        return GROUP_FOUNDERS
    if kind is HolderKind.EMPLOYEE:
        return GROUP_EMPLOYEES
    return GROUP_ADVISORS


# --------------------------------------------------------------------------------------
# Inputs: cap table, SAFEs, Series A
# --------------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class CommonHolder:
    """A holder of issued common stock or granted (outstanding) options."""

    name: str
    shares: int
    kind: HolderKind = HolderKind.FOUNDER

    def __post_init__(self) -> None:
        _require(bool(self.name.strip()), "common holder name must not be blank")
        _require(self.shares > 0, f"common holder {self.name!r} must hold a positive share count")


@dataclass(frozen=True, slots=True)
class PostMoneySafe:
    """A Y Combinator post-money SAFE.

    ``valuation_cap`` is the *post-money* cap. ``discount`` is a fraction (0.20 = 20% off the
    Series A price). A SAFE with neither converts at the Series A price.
    """

    holder: str
    investment: Decimal
    valuation_cap: Decimal | None = None
    discount: Decimal = ZERO
    pro_rata_right: bool = False

    def __post_init__(self) -> None:
        _require(bool(self.holder.strip()), "SAFE holder name must not be blank")
        _require(self.investment > ZERO, f"SAFE for {self.holder!r}: investment must be > 0")
        _require(
            ZERO <= self.discount < ONE,
            f"SAFE for {self.holder!r}: discount must satisfy 0 <= discount < 1",
        )
        if self.valuation_cap is not None:
            _require(
                self.valuation_cap > self.investment,
                f"SAFE for {self.holder!r}: post-money cap must exceed the investment "
                "(otherwise the SAFE would own 100% or more of the company)",
            )

    @property
    def cap_ownership(self) -> Decimal | None:
        """Ownership implied by the cap on a Company Capitalization basis (investment / cap)."""
        if self.valuation_cap is None:
            return None
        return self.investment / self.valuation_cap

    @property
    def cap_threshold(self) -> Decimal | None:
        """Cap divided by (1 - discount).

        The SAFE converts at the cap price iff this value is <= Company Capitalization
        multiplied by the Series A price. See DESIGN.md section 3.
        """
        if self.valuation_cap is None:
            return None
        return self.valuation_cap / (ONE - self.discount)


@dataclass(frozen=True, slots=True)
class PreferredTerms:
    """Liquidation terms shared by Series A and the SAFE shadow series that convert with it."""

    liquidation_multiple: Decimal = ONE
    participation: Participation = Participation.NONE
    participation_cap_multiple: Decimal | None = None
    seniority: int = 1

    def __post_init__(self) -> None:
        _require(self.liquidation_multiple > ZERO, "liquidation multiple must be > 0")
        _require(self.seniority >= 1, "seniority rank must be >= 1 (1 is most senior)")
        if self.participation is Participation.CAPPED:
            _require(
                self.participation_cap_multiple is not None
                and self.participation_cap_multiple >= self.liquidation_multiple,
                "capped participation requires a cap multiple >= the liquidation multiple",
            )
        else:
            _require(
                self.participation_cap_multiple is None,
                "participation cap multiple is only valid with capped participation",
            )


@dataclass(frozen=True, slots=True)
class SeriesARound:
    """A priced Series A round.

    ``pre_money`` is the headline pre-money valuation on a fully diluted basis that includes the
    converted SAFEs and the option pool top-up (the "option pool shuffle").
    ``target_pool_pct`` is the unissued option pool as a fraction of post-money fully diluted
    shares.
    """

    pre_money: Decimal
    new_money: Decimal
    target_pool_pct: Decimal = Decimal("0.10")
    terms: PreferredTerms = field(default_factory=PreferredTerms)
    lead_name: str = "Series A Lead"
    exercise_pro_rata: bool = True
    price_decimals: int = 6

    def __post_init__(self) -> None:
        _require(self.pre_money > ZERO, "Series A pre-money must be > 0")
        _require(self.new_money > ZERO, "Series A new money must be > 0")
        _require(
            ZERO <= self.target_pool_pct < ONE,
            "target option pool must satisfy 0 <= pool < 1",
        )
        _require(bool(self.lead_name.strip()), "lead investor name must not be blank")
        _require(2 <= self.price_decimals <= 10, "price_decimals must be between 2 and 10")


@dataclass(frozen=True, slots=True)
class DealScenario:
    """Everything needed to convert SAFEs and price a Series A."""

    company: str
    common_holders: tuple[CommonHolder, ...]
    unissued_pool: int
    safes: tuple[PostMoneySafe, ...]
    series_a: SeriesARound

    def __post_init__(self) -> None:
        _require(bool(self.company.strip()), "company name must not be blank")
        _require(len(self.common_holders) > 0, "at least one common holder is required")
        names = [holder.name for holder in self.common_holders]
        _require(len(set(names)) == len(names), "common holder names must be unique")
        _require(self.unissued_pool >= 0, "unissued option pool must be >= 0")
        cap_ratio = sum(
            (safe.cap_ownership or ZERO for safe in self.safes),
            ZERO,
        )
        _require(
            cap_ratio < ONE,
            "capped SAFEs imply >= 100% ownership in aggregate "
            f"(sum of investment / post-money cap = {cap_ratio:.4f})",
        )

    @property
    def issued_shares(self) -> int:
        """Issued common plus granted options (excludes the unissued pool)."""
        return sum(holder.shares for holder in self.common_holders)

    @property
    def pre_safe_shares(self) -> int:
        """Fully diluted share count before SAFEs convert (issued + unissued pool)."""
        return self.issued_shares + self.unissued_pool


# --------------------------------------------------------------------------------------
# Outputs: SAFE conversion, Series A pricing, cap table
# --------------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class SafeConversion:
    """How one SAFE converts at the Series A."""

    holder: str
    investment: Decimal
    valuation_cap: Decimal | None
    discount: Decimal
    cap_price: Decimal | None
    discount_price: Decimal
    conversion_price: Decimal
    binding: str
    shares: int
    pre_round_ownership: Decimal
    post_round_ownership: Decimal
    pro_rata_investment: Decimal

    @property
    def liquidation_preference_per_share(self) -> Decimal:
        """SAFE Preferred carries a preference equal to its conversion price per share."""
        return self.conversion_price


@dataclass(frozen=True, slots=True)
class SeriesAAllocation:
    """Dollars and shares that one investor takes in the Series A."""

    holder: str
    investment: Decimal
    shares: int
    is_pro_rata: bool


@dataclass(frozen=True, slots=True)
class CapTableRow:
    """One holder/security line at three points in time."""

    holder: str
    security: str
    group: str
    shares_before_safes: int
    shares_pre_round: int
    shares_post_round: int
    pct_before_safes: Decimal
    pct_pre_round: Decimal
    pct_post_round: Decimal

    @property
    def dilution_pp(self) -> Decimal:
        """Change in ownership from the post-SAFE, pre-Series A cap table to post-round (pp)."""
        return (self.pct_post_round - self.pct_pre_round) * Decimal(100)


@dataclass(frozen=True, slots=True)
class SeriesAResult:
    """Fully solved Series A: price, SAFE conversions, allocations and the cap table."""

    scenario: DealScenario
    price_per_share: Decimal
    pre_money: Decimal
    new_money: Decimal
    post_money: Decimal
    effective_post_money: Decimal
    company_capitalization_shares: int
    pool_top_up: int
    series_a_shares: int
    fully_diluted_post: int
    safe_conversions: tuple[SafeConversion, ...]
    allocations: tuple[SeriesAAllocation, ...]
    cap_table: tuple[CapTableRow, ...]

    @property
    def post_pool_shares(self) -> int:
        return self.scenario.unissued_pool + self.pool_top_up

    @property
    def post_pool_pct(self) -> Decimal:
        return Decimal(self.post_pool_shares) / Decimal(self.fully_diluted_post)

    def group_pct_pre_round(self, group: str) -> Decimal:
        return sum((row.pct_pre_round for row in self.cap_table if row.group == group), ZERO)

    def group_pct_post(self, group: str) -> Decimal:
        return sum((row.pct_post_round for row in self.cap_table if row.group == group), ZERO)


# --------------------------------------------------------------------------------------
# Exit waterfall
# --------------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class HolderShares:
    holder: str
    shares: int
    group: str = ""

    def __post_init__(self) -> None:
        _require(bool(self.holder.strip()), "holder name must not be blank")
        _require(self.shares > 0, f"holder {self.holder!r} must hold a positive share count")


@dataclass(frozen=True, slots=True)
class ShareClass:
    """A class of equity in the exit waterfall.

    Preferred classes carry ``terms`` and an ``issue_price`` (the per-share amount the 1x
    preference is measured on) plus ``invested`` cash for MOIC reporting.
    """

    name: str
    kind: ShareClassKind
    holders: tuple[HolderShares, ...]
    issue_price: Decimal = ZERO
    invested: Decimal = ZERO
    terms: PreferredTerms | None = None

    def __post_init__(self) -> None:
        _require(bool(self.name.strip()), "share class name must not be blank")
        _require(len(self.holders) > 0, f"share class {self.name!r} must have holders")
        _require(self.invested >= ZERO, f"share class {self.name!r}: invested must be >= 0")
        if self.kind is ShareClassKind.PREFERRED:
            _require(self.terms is not None, f"preferred class {self.name!r} requires terms")
            _require(self.issue_price > ZERO, f"preferred class {self.name!r} needs issue_price")
        else:
            _require(self.terms is None, f"common class {self.name!r} cannot carry terms")

    @property
    def shares(self) -> int:
        return sum(holder.shares for holder in self.holders)


@dataclass(frozen=True, slots=True)
class ExitAssumptions:
    """Exit grid plus deductions applied before equity holders are paid."""

    exit_values: tuple[Decimal, ...] = DEFAULT_EXIT_VALUES
    debt: Decimal = ZERO
    transaction_cost_pct: Decimal = ZERO
    pool_grant_fraction: Decimal = ONE

    def __post_init__(self) -> None:
        _require(len(self.exit_values) > 0, "at least one exit value is required")
        _require(all(value > ZERO for value in self.exit_values), "exit values must be > 0")
        _require(self.debt >= ZERO, "debt must be >= 0")
        _require(
            ZERO <= self.transaction_cost_pct < ONE,
            "transaction cost must satisfy 0 <= pct < 1",
        )
        _require(
            ZERO <= self.pool_grant_fraction <= ONE,
            "pool grant fraction must satisfy 0 <= fraction <= 1",
        )


@dataclass(frozen=True, slots=True)
class ClassPayout:
    class_name: str
    kind: ShareClassKind
    payout: Decimal
    treatment: str


@dataclass(frozen=True, slots=True)
class HolderPayout:
    holder: str
    class_name: str
    group: str
    shares: int
    payout: Decimal
    invested: Decimal

    @property
    def moic(self) -> Decimal | None:
        """Multiple on invested capital, or ``None`` for holders with no cash invested."""
        if self.invested <= ZERO:
            return None
        return self.payout / self.invested


@dataclass(frozen=True, slots=True)
class WaterfallResult:
    exit_value: Decimal
    net_proceeds: Decimal
    common_price_per_share: Decimal
    class_payouts: tuple[ClassPayout, ...]
    holder_payouts: tuple[HolderPayout, ...]

    @property
    def total_distributed(self) -> Decimal:
        return sum((item.payout for item in self.class_payouts), ZERO)


@dataclass(frozen=True, slots=True)
class DealSimulation:
    """A priced round and its waterfall across the exit grid."""

    series_a: SeriesAResult
    share_classes: tuple[ShareClass, ...]
    waterfalls: tuple[WaterfallResult, ...]


# --------------------------------------------------------------------------------------
# AI unit-economics stress test
# --------------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class UnitEconomics:
    """Inputs for the gross-margin stress test.

    ``reference_arr_multiple`` is the EV/ARR multiple the market pays at
    ``reference_gross_margin``. ``margin_penalty_exponent`` = 1 prices on pure gross-profit
    parity; values above 1 add a premium penalty for sub-reference margins.
    """

    arr: Decimal
    reference_gross_margin: Decimal
    reference_arr_multiple: Decimal
    gross_margins: tuple[Decimal, ...]
    margin_penalty_exponent: Decimal = ONE
    target_gross_margin: Decimal | None = None
    margin_expansion_credit: Decimal = ZERO

    def __post_init__(self) -> None:
        _require(self.arr > ZERO, "ARR must be > 0")
        _require(
            ZERO < self.reference_gross_margin <= ONE,
            "reference gross margin must satisfy 0 < margin <= 1",
        )
        _require(self.reference_arr_multiple > ZERO, "reference ARR multiple must be > 0")
        _require(len(self.gross_margins) > 0, "at least one gross margin scenario is required")
        _require(
            all(ZERO < margin <= ONE for margin in self.gross_margins),
            "gross margin scenarios must satisfy 0 < margin <= 1",
        )
        _require(self.margin_penalty_exponent > ZERO, "margin penalty exponent must be > 0")
        _require(
            ZERO <= self.margin_expansion_credit <= ONE,
            "margin expansion credit must satisfy 0 <= credit <= 1",
        )
        if self.target_gross_margin is not None:
            _require(
                ZERO < self.target_gross_margin <= ONE,
                "target gross margin must satisfy 0 < margin <= 1",
            )
        elif self.margin_expansion_credit > ZERO:
            raise InvalidDealError("margin expansion credit requires a target gross margin")


@dataclass(frozen=True, slots=True)
class MarginScenario:
    """Series A outcome at one gross-margin assumption."""

    gross_margin: Decimal
    effective_gross_margin: Decimal
    cogs_per_revenue_dollar: Decimal
    implied_arr_multiple: Decimal
    implied_gross_profit_multiple: Decimal
    implied_pre_money: Decimal
    arr_required_for_reference_valuation: Decimal
    result: SeriesAResult | None
    note: str
    series_a_ownership: Decimal | None
    safe_ownership: Decimal | None
    founders_post_ownership: Decimal | None
    founders_dilution_pp: Decimal | None
    founders_delta_vs_reference_pp: Decimal | None


@dataclass(frozen=True, slots=True)
class StressReport:
    unit_economics: UnitEconomics
    reference_pre_money: Decimal
    reference_result: SeriesAResult | None
    scenarios: tuple[MarginScenario, ...]
