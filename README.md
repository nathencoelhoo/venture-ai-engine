# AlphaGraph-AI &nbsp;|&nbsp; `venture-ai-engine`

**A local-first AI venture intelligence, technical diligence and deal-structuring engine for funds that back AI founders.**

[![CI](https://github.com/nathencoelhoo/venture-ai-engine/actions/workflows/ci.yml/badge.svg)](https://github.com/nathencoelhoo/venture-ai-engine/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12%20%7C%203.13-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Ruff](https://img.shields.io/badge/lint-ruff-261230.svg)](https://docs.astral.sh/ruff/)
[![Mypy: strict](https://img.shields.io/badge/types-mypy%20strict-2a6db2.svg)](https://mypy-lang.org/)
[![DuckDB](https://img.shields.io/badge/storage-DuckDB-FFF000.svg)](https://duckdb.org/)

> **Phases 1 and 2 of 3 are implemented here:** the deterministic deal and waterfall engine, the
> DuckDB schema with migrations, the CLI, CI, and the async signal radar (GitHub, HuggingFace,
> arXiv/OpenAlex and SEC Form D collectors, with explainable scoring). Phase 3 (IC memo swarm and MCP
> server) is specified in [`DESIGN.md`](DESIGN.md) and is not built yet.

## Why this exists

Most AI seed rounds are a stack of post-money SAFEs that all convert at once into a priced Series A
with an option pool top-up, and most spreadsheet models of that are subtly wrong. AI companies add a
second twist: inference and GPU cost drag gross margin from software-like 80% toward 45%, which
should change both the valuation you are willing to pay and the dilution everyone takes.

AlphaGraph-AI gives you an exact, testable answer to:

* How do **stacked post-money SAFEs with different caps and discounts** convert, and which term binds?
* What does the **option pool shuffle** do to founders versus new investors?
* Who gets what at exits from **$10M to $5B** under 1x non-participating, participating or capped terms?
* How does **gross margin (45% vs 80%)** re-rate the ARR multiple, the Series A and founder dilution?

## Architecture

```mermaid
flowchart LR
    subgraph Phase1["Phase 1 - implemented"]
        CLI["venture-ai CLI\nTyper + Rich"] --> SCH["Pydantic v2\nboundary validation"]
        SCH --> ENG["Deal / Waterfall Engine\nDecimal, deterministic"]
        ENG --> FR["Polars frames"]
        CLI --> DB[("DuckDB\ncompanies, founders, signals,\ndeals, ic_memos")]
        ENG --> DB
    end
    subgraph Phase2["Phase 2 - implemented"]
        RADAR["Async Signal Radar\nGitHub, HuggingFace,\narXiv, SEC Form D"] --> DB
    end
    subgraph Phase3["Phase 3 - planned"]
        SWARM["Bull / Bear IC memo swarm"] --> DB
        MCP["Claude MCP server"] --> ENG
        MCP --> DB
    end
```

## Quickstart

Requires Python 3.11+.

```bash
git clone https://github.com/nathencoelhoo/venture-ai-engine.git
cd venture-ai-engine

# with uv (recommended)
uv venv && source .venv/bin/activate
uv pip install -e ".[dev]"

# or with pip
python -m venv .venv && source .venv/bin/activate
python -m pip install -e ".[dev]"

venture-ai init-db                    # create ./data/venture_ai.duckdb and apply migrations
venture-ai simulate-deal --example    # SAFEs -> Series A -> waterfall -> AI margin stress
```

On Windows PowerShell, activate the environment with `.venv\Scripts\Activate.ps1` instead of
`source .venv/bin/activate`.

Run the quality gates exactly as CI does:

```bash
ruff check .
mypy
pytest --cov=src --cov-report=term-missing
```

## CLI

| Command | What it does |
|---|---|
| `venture-ai init-db [--db-path PATH]` | Creates or upgrades the DuckDB database and lists the schema |
| `venture-ai simulate-deal --example` | Runs the bundled AI seed-to-Series-A deal |
| `venture-ai simulate-deal --input deal.json [--save] [--detail-exit 750000000]` | Runs your own deal; `--save` persists the SAFEs and Series A to DuckDB |
| `venture-ai stress-test --example \| --input deal.json` | Gross-margin stress table only |

`simulate-deal` prints, in order: Series A pricing, SAFE conversion mechanics, cap-table dilution
(before SAFEs, post-SAFE, post-Series A), an exit waterfall sweep from $10M to $5B with MOICs, a
per-holder payout table at a chosen exit, and the AI unit-economics stress table.

### Input format

See [`examples/sample_ai_seed_round.json`](examples/sample_ai_seed_round.json). Highlights:

```jsonc
{
  "company": "Meridian Inference Labs",
  "common_holders": [{ "name": "Founder A (CEO)", "shares": 4500000, "kind": "founder" }],
  "unissued_pool": 1000000,
  "safes": [
    { "holder": "Seed Lead Capital", "investment": 2000000, "valuation_cap": 15000000,
      "discount": 0, "pro_rata_right": true }
  ],
  "series_a": {
    "pre_money": 60000000, "new_money": 20000000, "target_pool_pct": 0.10,
    "liquidation_multiple": 1, "participation": "none", "seniority": 1
  },
  "exit": { "exit_values": [10000000, 100000000, 1000000000], "transaction_cost_pct": 0.02 },
  "unit_economics": { "arr": 3000000, "reference_gross_margin": 0.8,
                      "reference_arr_multiple": 20, "gross_margins": [0.45, 0.65, 0.8] }
}
```

Unknown keys are rejected, so a typo like `valuaton_cap` is an error, never a silent default.
`participation` is `none`, `full` or `capped` (with `participation_cap_multiple`).

## Signal radar (Phase 2)

The radar collects public signals about the companies you track, stores them in DuckDB, and ranks
them with a score you can fully explain.

| Source | Signal |
|---|---|
| GitHub | Stars and star velocity (stars per week) per repository |
| HuggingFace | 30-day downloads and likes per model and dataset |
| arXiv + OpenAlex | Papers in the last year and their citations |
| SEC EDGAR | Form D private-placement filings (amount sold, date, investors) |

```bash
# who you are (required: SEC EDGAR rejects anonymous clients) and optional API tokens
export VENTURE_AI_CONTACT=you@example.com
export GITHUB_TOKEN=...          # needed for star velocity (see below); also lifts the 60/hour limit
export HF_TOKEN=...              # optional
export OPENALEX_API_KEY=...      # optional

venture-ai company add "Meridian Inference Labs" --github-org meridian-ai --hf-org meridian
venture-ai radar target add --company "Meridian Inference Labs" --type arxiv_query 'all:"Meridian Inference"'
venture-ai radar target add --company "Meridian Inference Labs" --type sec_cik 1234567

venture-ai radar run                 # collect (re-running is safe: signals are de-duplicated)
venture-ai radar signals             # latest stored observations
venture-ai radar score --explain     # ranked, with every component visible
venture-ai radar runs                # run log: what succeeded, failed, and why
```

In Windows PowerShell set the variables with `$env:VENTURE_AI_CONTACT = "you@example.com"`.

**GitHub token.** GitHub's stargazers endpoint answers `401 Requires authentication` to anonymous
requests, so star velocity is only collected when `GITHUB_TOKEN` is set. Without it you still get
each repository's star count, and the run log says that velocity was skipped. A fine-grained token
with read access to public repositories is enough. Anonymous access is also limited to 60
requests per hour per IP address, shared with everyone behind the same address.

**Running on Google Colab.** Colab works well for a first run (Python 3.11 or newer is required;
Colab currently provides it):

```python
!git clone https://github.com/nathencoelhoo/venture-ai-engine.git
%cd venture-ai-engine
!pip install -q -e .

import os
from google.colab import userdata          # add GITHUB_TOKEN under the key icon (Secrets)
os.environ["COLUMNS"] = "180"
os.environ["VENTURE_AI_CONTACT"] = "you@example.com"
os.environ["GITHUB_TOKEN"] = userdata.get("GITHUB_TOKEN")

!venture-ai company add "Hugging Face" --github-org huggingface --hf-org huggingface
!venture-ai radar run
!venture-ai radar runs
```

Never paste a token into a cell. Files under `/content` disappear when the runtime resets, so
copy `data/venture_ai.duckdb` to Google Drive if you want to keep your data.

**Finding the right accounts.** `venture-ai radar discover --company NAME` searches GitHub for the
company's organisation and queues likely matches. Nothing is linked automatically: review with
`venture-ai radar candidates`, then `confirm ID` or `reject ID`.

**Reading the score.** Each metric becomes a percentile within the companies you track, and the
score is the weighted mean over the signals that could be ranked (`coverage` shows how much of
the total weight that was). A metric needs at least two companies to be ranked at all, and with
only a couple of companies the numbers are not meaningful; track a handful of comparable
companies before reading anything into a ranking. The full method is in
[`DESIGN.md`](DESIGN.md) section 4.3.

**Politeness built in.** Per-host request spacing, retries with backoff, `Retry-After` and
GitHub rate-limit handling, a one-connection cap for arXiv, SEC requests kept under EDGAR's
10-per-second ceiling, and credentials that are only ever sent to their own host.

## What the example produces

Values below were computed by the engine for `examples/sample_ai_seed_round.json`
(four SAFEs totalling $3.5M, a $20M Series A at $60M pre-money, 10% post-round pool, 1x
non-participating preferred).

**Series A price per share: $4.529103.** Founders go from **64.10%** after SAFE conversion to
**45.29%** after the Series A and pool top-up.

| SAFE | Binding term | Conversion price | Pre-A % | Post-A % |
|---|---|---|---|---|
| Pre-seed Angels ($500K, $8M cap) | cap | $0.640959 | 6.25% | 4.42% |
| Seed Lead Capital ($2M, $15M cap, pro-rata) | cap | $1.201798 | 13.33% | 9.42% |
| Compute Credits Fund ($750K, $20M cap, 20% disc., pro-rata) | cap | $1.602397 | 3.75% | 2.65% |
| Strategic Angel ($250K, uncapped, 20% disc.) | discount | $3.623282 | 0.55% | 0.39% |

**AI gross-margin stress** ($3M ARR, 20x ARR at an 80% reference margin, $20M raise held constant):

| Gross margin | EV / ARR | Pre-money | Series A owns | Founders own post-A | Founders vs. 80% case |
|---|---|---|---|---|---|
| 80% | 20.00x | $60.00M | 25.00% | 45.29% | baseline |
| 65% | 16.25x | $48.75M | 29.09% | 42.36% | -2.93 pp |
| 55% | 13.75x | $41.25M | 32.65% | 39.81% | -5.48 pp |
| 45% | 11.25x | $33.75M | 37.21% | 36.54% | -8.75 pp |

**Exit waterfall highlights** (2% transaction costs): at a $10M exit the preference stack absorbs
everything (founders receive $0; Series A recovers 0.42x); at $100M Series A earns 1.22x; at $1B
founders receive about $443.9M and Series A earns 12.25x.

*The ARR multiple is an input, not a forecast. Calibrate it to current comps; the tool shows the
sensitivity.*

## Repository layout

```
venture-ai-engine/
├── DESIGN.md                      # architecture blueprint (all 3 phases, Mermaid diagrams)
├── README.md
├── LICENSE                        # MIT
├── pyproject.toml                 # PEP 621; hatchling; ruff, mypy --strict, pytest config
├── Makefile
├── .github/workflows/ci.yml       # ruff, mypy, pytest on every push and pull request
├── examples/
│   └── sample_ai_seed_round.json
├── src/
│   ├── cli.py                     # Typer + Rich CLI
│   ├── core/
│   │   ├── database.py            # DuckDB init, migration manager, typed writes
│   │   └── persistence.py         # save a simulated deal to DuckDB
│   ├── radar/                     # Phase 2: async signal radar
│   │   ├── http.py                # throttled, retrying HTTP client
│   │   ├── collectors/            # github, huggingface, arxiv, openalex, sec
│   │   ├── runner.py              # concurrent, failure-isolated runs
│   │   ├── store.py               # idempotent persistence, run log, candidate queue
│   │   ├── resolve.py             # entity-match scoring and GitHub org discovery
│   │   ├── scoring.py             # explainable composite score
│   │   └── cli.py                 # `company` and `radar` commands
│   └── waterfall/
│       ├── models.py              # frozen dataclasses (stdlib only)
│       ├── engine.py              # SAFE conversion, Series A, waterfall, margin stress (stdlib only)
│       ├── schemas.py             # Pydantic v2 boundary validation
│       ├── frames.py              # Polars adapters
│       └── examples.py            # bundled example for --example
└── tests/
    ├── test_waterfall.py          # SAFE math, pool shuffle, waterfall edge cases, stress tester
    ├── test_database.py           # schema integrity, migrations, constraints, persistence
    ├── test_schemas.py            # validation matrix
    ├── test_frames.py             # Polars frames
    ├── test_cli.py                # end-to-end CLI
    ├── test_radar_*.py            # HTTP client, collectors, storage, scoring, runner, CLI
    ├── radar_support.py           # fake web, fake clock, client factory (offline tests)
    └── fixtures/                  # hand-built arXiv, SEC and HuggingFace samples
```

The importable package is `src` (matching the layout above). See `DESIGN.md` section 6 if you want
to rename it before publishing to PyPI.

## Roadmap

| Phase | Theme | Status | Deliverables |
|---|---|---|---|
| **1** | Foundation, deal and waterfall engine, CI | Implemented | DuckDB schema + migrations, stacked post-money SAFEs, Series A conversion with option pool shuffle, 1x / participating / capped waterfall, pro-rata, AI margin stress tester, Rich CLI, `ruff` + `mypy --strict` + `pytest` CI |
| **2** | Async Signal Radar | Implemented | GitHub stars and velocity, HuggingFace downloads, arXiv/OpenAlex citations, SEC Form D filings; rate-limited async collectors; entity-match queue with human review; explainable scoring; run log; offline fixture tests |
| **3** | IC Memo Swarm + MCP | Planned | Bull/Bear/Diligence/Structuring/Red-team agents grounded in stored evidence, IC Chair memo to `ic_memos`, Claude MCP server exposing the engine and the data |

## Scope and honesty

* Models the standard YC **post-money** SAFE and NVCA-style preferred. Pre-money SAFEs, notes, MFN
  terms, anti-dilution, cumulative dividends and option strikes are not modelled (see `DESIGN.md`
  section 3.7). Always reconcile against the signed documents.
* The radar's collectors are fully tested offline against fixtures built from the services'
  documented formats. HuggingFace has also been run live. GitHub has been run live for stars
  (velocity needs a token and has not been run live yet). arXiv, OpenAlex and SEC rest on
  documentation checks and fixtures so far, and the SEC Form D field names are the least
  verified part; see `DESIGN.md` section 4.3 for the per-source status.
* Scores are relative to the companies you track and are a prioritisation aid, not a valuation.
* Nothing here is investment, legal or tax advice.

## License

[MIT](LICENSE)
