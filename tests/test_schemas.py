"""Tests for Pydantic boundary validation and the bundled example deal."""

import json
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from src.waterfall.engine import price_series_a
from src.waterfall.examples import EXAMPLE_DEAL_JSON
from src.waterfall.models import DEFAULT_EXIT_VALUES, InvalidDealError, Participation
from src.waterfall.schemas import DealInput, load_deal_file, load_deal_json

EXAMPLE_FILE = Path(__file__).resolve().parent.parent / "examples" / "sample_ai_seed_round.json"


def raw_deal() -> dict[str, Any]:
    loaded: dict[str, Any] = json.loads(EXAMPLE_DEAL_JSON)
    return loaded


def load(raw: dict[str, Any]) -> DealInput:
    return load_deal_json(json.dumps(raw))


# --------------------------------------------------------------------------------------
# The bundled example
# --------------------------------------------------------------------------------------


def test_bundled_example_matches_the_file_in_examples() -> None:
    assert EXAMPLE_FILE.read_text(encoding="utf-8") == EXAMPLE_DEAL_JSON


def test_example_file_loads_and_prices_to_the_documented_series_a_price() -> None:
    deal = load_deal_file(EXAMPLE_FILE)
    result = price_series_a(deal.to_scenario())
    assert result.price_per_share == Decimal("4.529103")
    assert [c.binding for c in result.safe_conversions] == ["cap", "cap", "cap", "discount"]


def test_example_values_parse_as_exact_decimals_not_binary_floats() -> None:
    deal = load_deal_file(EXAMPLE_FILE)
    assert deal.safes[2].discount == Decimal("0.2")
    assert deal.exit.transaction_cost_pct == Decimal("0.02")
    assert deal.series_a.target_pool_pct == Decimal("0.1")


def test_conversion_to_domain_objects() -> None:
    deal = load_deal_file(EXAMPLE_FILE)
    scenario = deal.to_scenario()
    assumptions = deal.to_exit_assumptions()
    economics = deal.to_unit_economics()
    assert scenario.company == "Meridian Inference Labs"
    assert len(scenario.safes) == 4
    assert scenario.safes[3].valuation_cap is None
    assert scenario.series_a.terms.participation is Participation.NONE
    assert len(assumptions.exit_values) == 11
    assert assumptions.exit_values[0] == Decimal(10_000_000)
    assert assumptions.exit_values[-1] == Decimal(5_000_000_000)
    assert economics is not None
    assert economics.gross_margins[0] == Decimal("0.45")


# --------------------------------------------------------------------------------------
# Defaults
# --------------------------------------------------------------------------------------


def test_minimal_deal_applies_defaults() -> None:
    deal = load(
        {
            "company": "Tiny",
            "common_holders": [{"name": "Founder", "shares": 1000}],
            "series_a": {"pre_money": 10_000_000, "new_money": 2_000_000},
        }
    )
    assert deal.safes == []
    assert deal.unissued_pool == 0
    assert deal.series_a.target_pool_pct == Decimal("0.10")
    assert deal.series_a.participation == "none"
    assert tuple(deal.to_exit_assumptions().exit_values) == DEFAULT_EXIT_VALUES
    assert deal.to_unit_economics() is None


# --------------------------------------------------------------------------------------
# Rejections
# --------------------------------------------------------------------------------------


def test_unknown_keys_are_rejected_at_every_level() -> None:
    top = raw_deal()
    top["bogus"] = 1
    with pytest.raises(ValidationError):
        load(top)
    nested = raw_deal()
    nested["safes"][0]["valuaton_cap"] = 5_000_000  # a typo must never become a silent default
    with pytest.raises(ValidationError):
        load(nested)


def test_missing_required_sections_are_rejected() -> None:
    raw = raw_deal()
    del raw["series_a"]
    with pytest.raises(ValidationError):
        load(raw)
    raw = raw_deal()
    raw["common_holders"] = []
    with pytest.raises(ValidationError):
        load(raw)


@pytest.mark.parametrize(
    ("path", "value"),
    [
        (("safes", 0, "investment"), -1),
        (("safes", 0, "investment"), 0),
        (("safes", 0, "discount"), 1),
        (("safes", 0, "discount"), -0.1),
        (("safes", 0, "valuation_cap"), 0),
        (("series_a", "pre_money"), 0),
        (("series_a", "target_pool_pct"), 1),
        (("series_a", "participation"), "super_participating"),
        (("series_a", "seniority"), 0),
        (("common_holders", 0, "shares"), 0),
        (("common_holders", 0, "shares"), "4500000"),
        (("common_holders", 0, "shares"), 1.5),
        (("common_holders", 0, "kind"), "investor"),
        (("exit", "transaction_cost_pct"), 1),
        (("exit", "exit_values"), []),
        (("unit_economics", "gross_margins"), []),
        (("unit_economics", "reference_gross_margin"), 1.5),
        (("safes", 0, "investment"), True),
        (("safes", 0, "investment"), "not-a-number"),
        (("safes", 0, "pro_rata_right"), "yes"),
    ],
)
def test_invalid_values_are_rejected(path: tuple[str | int, ...], value: object) -> None:
    raw = raw_deal()
    target: Any = raw
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value
    with pytest.raises(ValidationError):
        load(raw)


def test_malformed_json_is_a_validation_error() -> None:
    with pytest.raises(ValidationError):
        load_deal_json("{not json")


def test_schema_accepts_but_domain_rejects_cap_below_investment() -> None:
    raw = raw_deal()
    raw["safes"][0]["investment"] = 9_000_000
    raw["safes"][0]["valuation_cap"] = 8_000_000
    deal = load(raw)
    with pytest.raises(InvalidDealError, match="cap must exceed"):
        deal.to_scenario()


def test_schema_models_are_frozen_and_forbid_extra_keys() -> None:
    assert DealInput.model_config.get("frozen") is True
    assert DealInput.model_config.get("extra") == "forbid"
