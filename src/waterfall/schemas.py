"""Pydantic v2 boundary schemas: validate untrusted JSON, then convert to the domain model.

The financial core in ``src.waterfall.engine`` only ever sees validated, immutable dataclasses.
This module is the single place where user-supplied numbers enter the system:

* unknown keys are rejected (``extra="forbid"``) so typos never silently become defaults;
* numbers are parsed through ``Decimal(str(value))`` so ``0.2`` means exactly 0.2, never the
  nearest binary float; booleans, NaN and infinities are rejected;
* share counts, names and flags use strict types (no ``"100"`` -> ``100`` coercion).
"""

from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import (
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    StrictBool,
    StrictInt,
    StrictStr,
)

from src.waterfall.models import (
    DEFAULT_EXIT_VALUES,
    CommonHolder,
    DealScenario,
    ExitAssumptions,
    HolderKind,
    Participation,
    PostMoneySafe,
    PreferredTerms,
    SeriesARound,
    UnitEconomics,
)


def _coerce_decimal(value: Any) -> Decimal:
    """Parse int, float, str or Decimal into a finite Decimal without binary-float artifacts."""
    if isinstance(value, bool):
        raise ValueError("booleans are not valid numbers")
    if isinstance(value, Decimal):
        parsed = value
    elif isinstance(value, int | float | str):
        try:
            parsed = Decimal(str(value).strip())
        except InvalidOperation as error:
            raise ValueError(f"{value!r} is not a valid number") from error
    else:
        raise ValueError(f"expected a number, got {type(value).__name__}")
    if not parsed.is_finite():
        raise ValueError("number must be finite")
    return parsed


Number = Annotated[Decimal, BeforeValidator(_coerce_decimal)]
PositiveNumber = Annotated[Decimal, BeforeValidator(_coerce_decimal), Field(gt=0)]
NonNegativeNumber = Annotated[Decimal, BeforeValidator(_coerce_decimal), Field(ge=0)]
Fraction = Annotated[Decimal, BeforeValidator(_coerce_decimal), Field(ge=0, lt=1)]
UnitInterval = Annotated[Decimal, BeforeValidator(_coerce_decimal), Field(gt=0, le=1)]
Name = Annotated[StrictStr, Field(min_length=1, max_length=200)]


class _Schema(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, str_strip_whitespace=True)


class CommonHolderIn(_Schema):
    name: Name
    shares: Annotated[StrictInt, Field(gt=0)]
    kind: Literal["founder", "employee", "advisor"] = "founder"


class SafeIn(_Schema):
    holder: Name
    investment: PositiveNumber
    valuation_cap: PositiveNumber | None = None
    discount: Fraction = Decimal(0)
    pro_rata_right: StrictBool = False


class SeriesAIn(_Schema):
    pre_money: PositiveNumber
    new_money: PositiveNumber
    target_pool_pct: Fraction = Decimal("0.10")
    liquidation_multiple: PositiveNumber = Decimal(1)
    participation: Literal["none", "full", "capped"] = "none"
    participation_cap_multiple: PositiveNumber | None = None
    seniority: Annotated[StrictInt, Field(ge=1)] = 1
    lead_name: Name = "Series A Lead"
    exercise_pro_rata: StrictBool = True


def _default_exit_values() -> list[Decimal]:
    return list(DEFAULT_EXIT_VALUES)


class ExitIn(_Schema):
    exit_values: Annotated[list[PositiveNumber], Field(min_length=1, max_length=50)] = Field(
        default_factory=_default_exit_values
    )
    debt: NonNegativeNumber = Decimal(0)
    transaction_cost_pct: Fraction = Decimal(0)
    pool_grant_fraction: Annotated[
        Decimal, BeforeValidator(_coerce_decimal), Field(ge=0, le=1)
    ] = Decimal(1)


class UnitEconomicsIn(_Schema):
    arr: PositiveNumber
    reference_gross_margin: UnitInterval = Decimal("0.80")
    reference_arr_multiple: PositiveNumber
    gross_margins: Annotated[list[UnitInterval], Field(min_length=1, max_length=20)]
    margin_penalty_exponent: PositiveNumber = Decimal(1)
    target_gross_margin: UnitInterval | None = None
    margin_expansion_credit: Annotated[
        Decimal, BeforeValidator(_coerce_decimal), Field(ge=0, le=1)
    ] = Decimal(0)


class DealInput(_Schema):
    """Top-level document accepted by ``venture-ai simulate-deal --input``."""

    company: Name
    common_holders: Annotated[list[CommonHolderIn], Field(min_length=1)]
    unissued_pool: Annotated[StrictInt, Field(ge=0)] = 0
    safes: list[SafeIn] = Field(default_factory=list)
    series_a: SeriesAIn
    exit: ExitIn = Field(default_factory=ExitIn)
    unit_economics: UnitEconomicsIn | None = None

    def to_scenario(self) -> DealScenario:
        series_a = self.series_a
        return DealScenario(
            company=self.company,
            common_holders=tuple(
                CommonHolder(item.name, item.shares, HolderKind(item.kind))
                for item in self.common_holders
            ),
            unissued_pool=self.unissued_pool,
            safes=tuple(
                PostMoneySafe(
                    holder=item.holder,
                    investment=item.investment,
                    valuation_cap=item.valuation_cap,
                    discount=item.discount,
                    pro_rata_right=item.pro_rata_right,
                )
                for item in self.safes
            ),
            series_a=SeriesARound(
                pre_money=series_a.pre_money,
                new_money=series_a.new_money,
                target_pool_pct=series_a.target_pool_pct,
                terms=PreferredTerms(
                    liquidation_multiple=series_a.liquidation_multiple,
                    participation=Participation(series_a.participation),
                    participation_cap_multiple=series_a.participation_cap_multiple,
                    seniority=series_a.seniority,
                ),
                lead_name=series_a.lead_name,
                exercise_pro_rata=series_a.exercise_pro_rata,
            ),
        )

    def to_exit_assumptions(self) -> ExitAssumptions:
        return ExitAssumptions(
            exit_values=tuple(self.exit.exit_values),
            debt=self.exit.debt,
            transaction_cost_pct=self.exit.transaction_cost_pct,
            pool_grant_fraction=self.exit.pool_grant_fraction,
        )

    def to_unit_economics(self) -> UnitEconomics | None:
        economics = self.unit_economics
        if economics is None:
            return None
        return UnitEconomics(
            arr=economics.arr,
            reference_gross_margin=economics.reference_gross_margin,
            reference_arr_multiple=economics.reference_arr_multiple,
            gross_margins=tuple(economics.gross_margins),
            margin_penalty_exponent=economics.margin_penalty_exponent,
            target_gross_margin=economics.target_gross_margin,
            margin_expansion_credit=economics.margin_expansion_credit,
        )


def load_deal_json(text: str) -> DealInput:
    """Validate a JSON document. Raises ``pydantic.ValidationError`` on any schema violation."""
    return DealInput.model_validate_json(text)


def load_deal_file(path: Path) -> DealInput:
    """Read and validate a JSON deal file (UTF-8)."""
    return load_deal_json(path.read_text(encoding="utf-8"))
