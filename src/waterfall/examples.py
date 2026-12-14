"""Bundled example deal used by ``venture-ai simulate-deal --example``.

The JSON below is byte-for-byte identical to ``examples/sample_ai_seed_round.json``; a test
(``tests/test_schemas.py``) enforces that the two never drift apart.
"""

EXAMPLE_DEAL_JSON = """\
{
  "company": "Meridian Inference Labs",
  "common_holders": [
    {"name": "Founder A (CEO)", "shares": 4500000, "kind": "founder"},
    {"name": "Founder B (CTO)", "shares": 3500000, "kind": "founder"},
    {"name": "Granted options (ESOP)", "shares": 500000, "kind": "employee"}
  ],
  "unissued_pool": 1000000,
  "safes": [
    {
      "holder": "Pre-seed Angels",
      "investment": 500000,
      "valuation_cap": 8000000,
      "discount": 0,
      "pro_rata_right": false
    },
    {
      "holder": "Seed Lead Capital",
      "investment": 2000000,
      "valuation_cap": 15000000,
      "discount": 0,
      "pro_rata_right": true
    },
    {
      "holder": "Compute Credits Fund",
      "investment": 750000,
      "valuation_cap": 20000000,
      "discount": 0.2,
      "pro_rata_right": true
    },
    {
      "holder": "Strategic Angel (uncapped)",
      "investment": 250000,
      "valuation_cap": null,
      "discount": 0.2,
      "pro_rata_right": false
    }
  ],
  "series_a": {
    "pre_money": 60000000,
    "new_money": 20000000,
    "target_pool_pct": 0.1,
    "liquidation_multiple": 1,
    "participation": "none",
    "participation_cap_multiple": null,
    "seniority": 1,
    "lead_name": "Series A Lead",
    "exercise_pro_rata": true
  },
  "exit": {
    "exit_values": [
      10000000, 25000000, 50000000, 100000000, 250000000, 500000000,
      750000000, 1000000000, 2000000000, 3000000000, 5000000000
    ],
    "debt": 0,
    "transaction_cost_pct": 0.02,
    "pool_grant_fraction": 1
  },
  "unit_economics": {
    "arr": 3000000,
    "reference_gross_margin": 0.8,
    "reference_arr_multiple": 20,
    "gross_margins": [0.45, 0.55, 0.65, 0.8],
    "margin_penalty_exponent": 1,
    "target_gross_margin": null,
    "margin_expansion_credit": 0
  }
}
"""
