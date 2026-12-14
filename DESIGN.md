# AlphaGraph-AI (`venture-ai-engine`) - Architecture Blueprint

> **Status:** Phase 1 is implemented and tested in this repository. Phases 2 and 3 are
> specified here as a design contract; nothing in them exists in code yet.

## 1. Purpose, principles and non-goals

AlphaGraph-AI helps an AI-focused venture fund do three jobs with one local, auditable toolchain:

1. **Source** breakout technical founders early, from public signals.
2. **Audit** whether a company's technical moat is real, with evidence attached to every claim.
3. **Structure** the financing: model SAFEs, the priced round, dilution and exit payouts exactly.

### Engineering principles

| Principle | What it means in practice |
|---|---|
| **Local-first** | One DuckDB file on disk. No server, no SaaS dependency. Network access is only used for explicitly configured public data sources (Phase 2) and the model API (Phase 3). |
| **Deterministic where money is involved** | The deal engine is a pure function over `Decimal`. No LLM, clock, randomness or I/O touches a number that ends up in a term sheet discussion. |
| **LLMs reason, code computes** | Agents (Phase 3) may *call* the deal engine as a tool; they never do financial arithmetic themselves. |
| **Evidence or it did not happen** | Every claim in an IC memo must reference a stored signal or document id. Unreferenced claims are rejected by the memo validator. |
| **Validate at the boundary, trust inside** | Pydantic v2 validates untrusted input once; the core only sees immutable, validated dataclasses. |
| **Idempotent ingestion** | Re-running a collector never duplicates data (database `UNIQUE` constraints). |
| **Strict typing and lint** | `mypy --strict` and `ruff` run in CI on every push and pull request. |

### Non-goals

* Not a portfolio-accounting or fund-administration system.
* Not investment advice, and not a substitute for counsel: the engine models standard YC
  post-money SAFE and NVCA-style preferred mechanics; real documents control (see section 3.7).
* No scraping of sources whose terms forbid it. Only official public APIs are used.

## 2. System overview

```mermaid
flowchart LR
    subgraph P2["Phase 2 - Signal Radar (planned)"]
        GH["GitHub REST/GraphQL"]
        HF["HuggingFace Hub API"]
        AX["arXiv API + OpenAlex"]
        SEC["SEC EDGAR Form D"]
        COL["Async collectors\n(httpx, rate limiters, retries)"]
        ER["Entity resolution\ncompany <-> org <-> CIK"]
        SC["Signal scoring"]
        GH --> COL
        HF --> COL
        AX --> COL
        SEC --> COL
        COL --> ER --> SC
    end

    subgraph P1["Phase 1 - Foundation (implemented)"]
        DB[("DuckDB\ncompanies, founders,\nsignals, deals, ic_memos")]
        ENG["Deal / Waterfall Engine\nSAFEs, Series A, pool shuffle,\nwaterfall, AI margin stress"]
        CLI["Typer + Rich CLI"]
    end

    subgraph P3["Phase 3 - IC Swarm + MCP (planned)"]
        AG["Bull / Bear / Diligence /\nStructuring / Red-team agents"]
        CH["IC Chair synthesis"]
        MCP["Claude MCP server"]
        AG --> CH
    end

    SC --> DB
    CLI --> DB
    CLI --> ENG
    DB --> AG
    ENG -- "tool call" --> AG
    CH --> DB
    MCP --> DB
    MCP --> ENG
    USER(["Investor / Claude Desktop"]) --> CLI
    USER --> MCP
```

### Delivery plan and acceptance gates

| Phase | Scope | Exit criteria |
|---|---|---|
| **1** | Repo foundation, DuckDB schema + migrations, deterministic deal/waterfall engine, AI margin stress tester, CLI, CI | `ruff`, `mypy --strict`, `pytest` green in CI on Python 3.11-3.13; engine invariants (section 7) hold |
| **2** | Async signal radar for GitHub, HuggingFace, arXiv/OpenAlex and SEC Form D; entity resolution; scoring | Collectors replay from recorded fixtures with zero network; re-ingestion is a no-op; scoring reproducible from stored signals |
| **3** | Bull/Bear/Diligence/Structuring/Red-team swarm, IC Chair memo, MCP server | Every memo claim resolves to an evidence id; memo generation is replayable from a stored transcript; MCP tools pass schema tests |

## 3. Phase 1 - Deal engine (implemented)

### 3.1 Module map and dependency rule

```mermaid
flowchart TB
    CLI["src/cli.py\nTyper + Rich"]
    SCH["waterfall/schemas.py\nPydantic v2 (boundary)"]
    FR["waterfall/frames.py\nPolars adapters"]
    ENG["waterfall/engine.py\npure Decimal math"]
    MOD["waterfall/models.py\nfrozen dataclasses"]
    DB["core/database.py\nDuckDB + migrations"]
    PER["core/persistence.py"]

    CLI --> SCH
    CLI --> FR
    CLI --> ENG
    CLI --> DB
    CLI --> PER
    SCH --> MOD
    FR --> MOD
    ENG --> MOD
    PER --> DB
    PER --> MOD
```

**Rule:** `models.py` and `engine.py` import only the standard library. The financial core can
therefore be audited, fuzzed and reused (for example by the Phase 3 agents) without Pydantic,
Polars or DuckDB. Everything arrows *toward* `models.py`; nothing in the core imports I/O code.

### 3.2 DuckDB schema and migration manager

```mermaid
erDiagram
    companies ||--o{ founders : has
    companies ||--o{ signals : emits
    companies ||--o{ deals : raises
    companies ||--o{ ic_memos : evaluated_in
    deals ||--o{ ic_memos : informs

    companies {
        bigint id PK
        varchar name UK
        varchar sector
        varchar stage
        varchar github_org
        varchar huggingface_org
        varchar sec_cik
    }
    founders {
        bigint id PK
        bigint company_id FK
        varchar full_name
        boolean is_technical
        json prior_orgs
    }
    signals {
        bigint id PK
        bigint company_id FK
        varchar signal_type
        varchar source
        varchar source_ref
        double value
        timestamp observed_at
        json payload
    }
    deals {
        bigint id PK
        bigint company_id FK
        varchar deal_type
        decimal amount_usd
        decimal valuation_cap_usd
        decimal discount_rate
        decimal pre_money_usd
        decimal price_per_share
    }
    ic_memos {
        bigint id PK
        bigint company_id FK
        bigint deal_id FK
        int version
        varchar recommendation
        varchar thesis_md
    }
```

* **Signals** use one narrow table with a constrained `signal_type`
  (`github_stars`, `github_stars_velocity`, `hf_downloads`, `hf_likes`, `arxiv_papers`,
  `arxiv_citations`, `sec_form_d`). Source-specific detail (for example a Form D accession number
  and offering size) lives in the `payload` JSON column. `UNIQUE (company_id, signal_type,
  source_ref, observed_at)` makes collector re-runs idempotent.
* **Deals** model SAFEs and priced rounds in one table. Table-level `CHECK`s enforce that a SAFE
  carries no price per share and a priced round always has pre-money, post-money and price.
* **`ic_memos`** is versioned per company (`UNIQUE (company_id, version)`); the version is assigned
  inside the `INSERT`, so concurrent-looking calls cannot collide silently.
* **Views:** `v_latest_signals` (newest observation per company and signal type, using DuckDB
  `QUALIFY`) and `v_company_funding` (SAFE and priced-round totals).
* **Migrations** are ordered, immutable SQL. Each runs in one transaction with its
  `schema_migrations` row, so failure rolls back every statement. Applied migrations store a
  SHA-256 checksum that is re-verified on every run; editing history or opening a database that is
  newer than the code both fail loudly with `MigrationError`.
* **Identifiers** are sequence-backed `BIGINT`s, not UUIDs, which keeps DuckDB-to-Polars
  conversion simple and indexes compact.
* **Foreign-key caution:** DuckDB executes some `UPDATE`s as delete-then-insert, which conflicts
  with child-table foreign keys. The write helpers therefore never update parent rows
  (`get_or_create_company`).

### 3.3 Post-money SAFE conversion and Series A pricing

**Notation.** `I` = issued common plus granted options; `U0` = unissued pool; `S0 = I + U0`.
SAFE *i* has investment `Ii`, post-money cap `Ci` (or none) and discount `di`. The Series A has
pre-money `P` (fully diluted, including converted SAFEs and the pool top-up), new money `N` and
target post-round unissued pool fraction `p`. Unknowns are the Series A price `pi`, the Company
Capitalization `CC` (share count), and the pool top-up `T`.

**YC post-money SAFE mechanics.**

* *Company Capitalization* counts all issued shares, all converting securities (every SAFE),
  outstanding and promised options, and the **existing** unissued pool, but **not** the pool
  increase created for the Series A. Hence SAFE holders are diluted by the new money and the
  top-up, but not by each other.
* Cap price = `Ci / CC`. Discount price = `(1 - di) * pi`.
* Conversion price = `min(cap price, discount price, pi)`; SAFE shares = `Ii / conversion price`.
  (For a cap-only SAFE this is the YC "greater of standard preferred or safe preferred" rule: it
  never converts above the Series A price.)

**Regime lemma.** A SAFE converts at its cap iff `Ci / CC <= (1 - di) * pi`, that is,
`ti <= CC * pi` where `ti = Ci / (1 - di)`. The right side is one scalar shared by every SAFE.
Sorting capped SAFEs by `ti` therefore makes the set that converts at cap a *prefix* of the sorted
list, so only `n + 1` regimes exist, not `2^n`.

**Closed form within a regime.** Let `A` be the cap prefix and `D` the rest, with
`alpha = sum_A Ii/Ci` and `beta = sum_D Ii/(1 - di)`. Then

```
CC = (S0 + beta/pi) / (1 - alpha)               (SAFE shares = alpha*CC + beta/pi)
P  = pi * (S0 + alpha*CC + beta/pi + T)         (pre-money identity)
U0 + T = p * (P + N) / pi                       (pool target, post-money)
```

Multiplying through by `pi` makes both cases linear in `pi`:

```
Top-up needed (T > 0):   pi = [ P - p(P+N) - beta/(1-alpha) ] / [ I + alpha*S0/(1-alpha) ]
Pool already enough:     pi = [ (1-alpha)*P - beta ] / S0          (valid iff p(P+N)/pi <= U0)
```

The solver tries each of the `n + 1` regimes, solves the matching case, and accepts the first
regime whose `CC * pi` is consistent with the sorted thresholds. If none is, the pre-money is too
low to cover the SAFEs and pool, and a clear `InvalidDealError` is raised. This replaces fragile
iterative convergence with an exact, deterministic solve; the test suite cross-checks it against
an independent damped fixed-point iteration (section 7).

**Rounding policy** (mirrors law-firm practice): prices are rounded half-up to
`price_decimals` (default 6); SAFE and Series A shares are floored; the pool top-up is rounded to
the nearest share. Consequently ownership identities hold to about `1e-6` rather than exactly,
and the engine reports both the headline post-money and `effective_post_money = price * FD shares`.

**Pro-rata (YC side letter).** A SAFE holder's pro-rata share is `SAFE shares / CC`, and it may
buy that fraction of the Series A new money, carved out of the round (`N` is the total round; the
lead takes the remainder). If total pro-rata would exceed `N` it is scaled down proportionally.

**Shadow preferred.** SAFEs convert into a shadow series whose liquidation preference per share
equals its *conversion price* (so cash invested, not the Series A price, is protected), with the
same terms and seniority as the Series A.

### 3.4 Exit waterfall (breakpoint analysis)

Each preferred class *j* has `n` shares, preference `L = n * issue price * multiple`, participation
(none, full, or capped at total proceeds `K = cap multiple * n * issue price`), and a seniority
rank. For a given common price per share `p`, the total each class receives is

| Class | Proceeds f(p) |
|---|---|
| Common | `n * p` |
| 1x non-participating | `max(L, n * p)` (takes preference, or converts) |
| Participating | `L + n * p` |
| Capped participating | `max( min(L + n*p, K), n*p )` |

Total distributed `T(p)` is continuous, piecewise linear and strictly increasing (common stock
has positive shares), so for net proceeds `E >= sum(L)` the unique `p` with `T(p) = E` is found
**exactly** by locating the bracketing breakpoints (`L/n`, `(K-L)/n`, `K/n`) and interpolating.
This is the classic 409A-style breakpoint method and it yields every class's optimal conversion
decision simultaneously, with no iteration and no ordering ambiguity.

If `E < sum(L)` the common price is zero and preferences are paid by seniority; equal ranks are
pari passu and share the shortfall pro rata to their preference amounts.

```mermaid
flowchart TD
    A["Exit value"] --> B["Net proceeds E =\nmax(0, exit*(1-fee) - debt)"]
    B --> C{"E <= sum of\npreferences?"}
    C -- yes --> D["Pay by seniority rank;\npari passu pro rata inside a rank;\ncommon gets 0"]
    C -- no --> E["Build breakpoints from all classes"]
    E --> F["Find segment where T(p) brackets E"]
    F --> G["Interpolate exact common price p"]
    G --> H["Class payout f_j(p);\nconvert iff n*p > L (or > K)"]
    D --> I["Split class payouts to holders by shares"]
    H --> I
```

**Stated assumptions:** granted options and the granted fraction of the pool are treated as common
with strike ignored (the standard fully diluted approximation; the grant fraction is an input);
dividends are non-cumulative; there is no anti-dilution adjustment, management carve-out, escrow
or earn-out. Unissued pool shares are cancelled at exit and receive nothing beyond the granted
fraction.

### 3.5 AI unit-economics stress tester

AI products carry inference and GPU cost in COGS, so two companies with equal ARR can deserve very
different valuations. The stress tester prices on **gross-profit parity**:

```
multiple(g) = reference_multiple * ( g_eff / reference_margin ) ^ gamma
g_eff       = g + credit * (target_margin - g)         (optional margin-expansion credit)
pre_money   = ARR * multiple(g)
```

With `gamma = 1` the EV / gross-profit multiple is constant, so a 45%-margin company earns 45/80 of
the ARR multiple of an 80%-margin peer. `gamma > 1` adds a premium penalty for sub-scale margins.
For each margin the Series A is re-solved with the raise size, SAFEs, pool target and terms held
constant, and the report shows implied multiples, pre-money, the ARR needed to defend the
reference valuation (`reference_pre_money / multiple(g)`), the new-money ownership, the founders'
post-round ownership and their change versus the reference margin. Infeasible valuations (too low
to cover the SAFEs) are reported as such instead of raising. `margin_after_cost_shock` converts an
inference-cost increase into a new margin: `1 - (1 - g) * (1 + shock)`.

*The multiple is an input, not a forecast. Calibrate `reference_arr_multiple` to current market
comps; the tool shows the sensitivity, not the right answer.*

### 3.6 CLI

| Command | Purpose |
|---|---|
| `venture-ai init-db [--db-path]` | Create/upgrade the DuckDB file; print schema version and table inventory |
| `venture-ai simulate-deal --example \| --input FILE [--save] [--detail-exit USD]` | SAFE conversion, Series A pricing, cap-table dilution, exit waterfall sweep, per-holder detail, AI stress table; optionally persist to DuckDB |
| `venture-ai stress-test --example \| --input FILE` | Gross-margin stress table only |

### 3.7 Known limitations of Phase 1

Pre-money SAFEs and convertible notes, MFN SAFEs, multiple priced rounds, anti-dilution, cumulative
dividends, option strike prices, secondary sales and tax are not modelled. SAFE and charter language
varies; the engine implements the standard YC post-money form. Use it to reason and negotiate, then
reconcile against the signed documents and the company's own cap-table tool.

## 4. Phase 2 - Async Signal Radar (design)

### 4.1 Sources and what each contributes

| Source | Endpoint (public) | Signal produced | Notes |
|---|---|---|---|
| GitHub | REST `GET /repos/{owner}/{repo}` for stars; `GET /repos/{owner}/{repo}/stargazers` with `Accept: application/vnd.github.star+json` for `starred_at`; GraphQL for large repos | `github_stars`, `github_stars_velocity` | Authenticated token required for useful limits; respect `X-RateLimit-*` headers; velocity is windowed stars/week with robust smoothing |
| HuggingFace | Hub API model/dataset/space endpoints | `hf_downloads` (rolling 30-day), `hf_likes` | Downloads are the Hub's own counter; trend over repeated snapshots is the signal, not the absolute number |
| arXiv | `export.arxiv.org/api/query` (Atom) | `arxiv_papers` | Respect the documented request-spacing guideline (one request every few seconds) |
| Citations | OpenAlex `works` (`cited_by_count`) or Semantic Scholar Graph API | `arxiv_citations` | arXiv itself has no citation counts; resolve by title/DOI |
| SEC EDGAR | Daily index / `data.sec.gov` submissions for Form D filings | `sec_form_d` (amount sold; payload holds accession no., offering size, first-sale date, related persons) | A descriptive `User-Agent` with contact details is mandatory; stay far below EDGAR's published request-rate ceiling |

### 4.2 Architecture

```mermaid
sequenceDiagram
    autonumber
    participant S as Scheduler (CLI / cron)
    participant C as Collector (async)
    participant L as Rate limiter + cache
    participant X as External API
    participant N as Normalizer (Pydantic)
    participant E as Entity resolver
    participant D as DuckDB

    S->>C: run(source, targets, since)
    loop each target, bounded concurrency
        C->>L: acquire(token bucket for host)
        L->>X: HTTPS request (ETag / If-None-Match)
        X-->>L: 200 / 304 / 429
        L-->>C: response (retry with jittered backoff on 429/5xx)
        C->>N: raw JSON
        N->>E: validated record
        E->>D: INSERT signal ... ON CONFLICT DO NOTHING
    end
    C-->>S: run summary (new, duplicate, failed)
```

* **Concurrency:** `asyncio` plus `httpx.AsyncClient`, one token bucket per host, global
  semaphore, per-request timeout, bounded retries with exponential backoff and jitter. Honor
  `Retry-After`.
* **Idempotency:** the `signals` unique key plus conditional inserts; a collector run is safe to
  repeat or resume.
* **Entity resolution:** `companies.github_org`, `huggingface_org` and `sec_cik` are the join keys.
  Candidate matches (fuzzy name, domain, founder handle) are scored and **queued for human
  confirmation** rather than silently merged; a wrong merge poisons every downstream score.
* **Scoring:** per-signal robust z-scores within sector and age cohorts, composed into an
  explainable score (each component stored, nothing opaque). Weights live in versioned config.
* **Testing:** collectors are tested against recorded HTTP fixtures (no network in CI); property
  tests assert idempotency and monotonic cumulative counters.
* **Compliance:** official APIs only; tokens from environment variables, never stored in DuckDB;
  every request carries an identifying `User-Agent`.

## 5. Phase 3 - Multi-agent IC memo swarm and MCP server (design)

### 5.1 Swarm topology

```mermaid
flowchart TB
    IN["Company id + evidence bundle\n(signals, founders, deal terms)"] --> ORCH["Orchestrator"]

    ORCH --> TD["Technical Diligence Auditor\nmoat, defensibility, infra cost"]
    ORCH --> MK["Market Analyst\nTAM, competition, timing"]
    ORCH --> FS["Structuring Analyst\ncalls the Phase 1 engine"]

    TD --> BULL["Bull advocate"]
    MK --> BULL
    FS --> BULL
    TD --> BEAR["Bear advocate"]
    MK --> BEAR
    FS --> BEAR

    BULL <-->|"2 rebuttal rounds"| BEAR
    BULL --> RT["Red-team fact-checker\nverifies every cited evidence id"]
    BEAR --> RT
    RT --> CHAIR["IC Chair\nsynthesis + recommendation"]
    CHAIR --> VAL{"Memo validator\nschema + evidence coverage"}
    VAL -- fail --> ORCH
    VAL -- pass --> STORE[("ic_memos\n+ transcript")]
```

* **Typed contracts:** every agent returns a Pydantic model (claims each carrying `evidence_ids`,
  confidence, and a falsifier: "what would change my mind"). Free text is rendered *from* the
  structure, never parsed back out of it.
* **Grounding rule:** the validator rejects any claim whose `evidence_ids` do not resolve to rows in
  `signals`, `founders`, `deals` or an ingested document. Quantitative claims about financing must
  come from a Phase 1 tool call recorded in the transcript.
* **Adversarial structure:** Bull and Bear are prompted to *maximize* the strongest honest case for
  and against, then rebut each other. The red-team agent independently re-derives numeric claims
  and checks citations. The Chair must address every unrebutted bear point.
* **Determinism and audit:** model name, version, prompts, tool calls and full transcript are
  stored with the memo so any memo is reviewable and replayable; `ic_memos.version` supports
  re-runs as evidence changes.
* **Evaluation:** a fixed regression set of historical cases, scored on citation validity,
  numerical accuracy versus the engine, and rubric-graded reasoning. Changes to prompts or models
  must not regress these gates.
* **Human in the loop:** the output is a recommendation memo. Nothing in the system takes action
  on a deal.

### 5.2 Claude MCP server

```mermaid
flowchart LR
    CD["Claude Desktop / any MCP client"] <-->|"stdio JSON-RPC"| SRV["venture-ai MCP server"]
    SRV --> T1["tool: simulate_deal"]
    SRV --> T2["tool: stress_test_margins"]
    SRV --> T3["tool: company_signals"]
    SRV --> T4["tool: generate_ic_memo"]
    SRV --> R1["resource: ic_memo://company/version"]
    SRV --> R2["resource: schema://duckdb"]
    T1 --> ENG["Phase 1 engine"]
    T2 --> ENG
    T3 --> DB[("DuckDB")]
    T4 --> SW["Phase 3 swarm"]
    R1 --> DB
    R2 --> DB
```

* **Tools take the same validated JSON schemas as the CLI**, generated from the Pydantic models in
  `schemas.py`, so there is one source of truth for inputs.
* **Read-only by default:** database access is read-only unless a tool is explicitly a write tool
  (`generate_ic_memo`), and write tools are idempotent.
* **No arbitrary SQL tool**; typed queries only, to bound the blast radius of a confused model.

## 6. Cross-cutting concerns

* **Security:** secrets only via environment variables; `.env` is git-ignored; no credentials in the
  database; strict input validation (`extra="forbid"`, finite decimals, no boolean-as-number).
* **Reproducibility:** `Decimal` math, explicit rounding, frozen dataclasses; the same input always
  produces byte-identical output. `uv`/`pip` installs are pinned by lower bounds in
  `pyproject.toml`; CI tests Python 3.11, 3.12 and 3.13.
* **Performance:** DuckDB's columnar engine is more than adequate for millions of signal rows on a
  laptop; the waterfall solver is `O(k log k)` in the number of preferred classes per exit value.
* **Observability:** structured logging and run summaries for collectors (Phase 2); a transcript
  store for agents (Phase 3).
* **Package layout note:** the repository follows the layout `src/core`, `src/waterfall`,
  `src/cli.py`, so the importable top-level package is `src`. If you later publish to PyPI, rename
  it (for example `alphagraph`) with a single search-and-replace plus the `[project.scripts]` and
  `[tool.hatch]` entries.

## 7. Verification strategy (Phase 1)

| Layer | Technique |
|---|---|
| SAFE math | Hand-derived closed-form cases; **definitional invariants** taken straight from the SAFE (a cap-converting SAFE owns `I/C` of Company Capitalization; Series A investors own `N/(P+N)`; post-round pool equals target); regime tests (cap vs discount vs standard) |
| Pricing solver | Cross-check against an **independent** floating-point damped fixed-point solver across several pre-money / pool combinations |
| Waterfall | Hand-derived 1x / participating / capped / multiple / seniority / pari passu cases; **brute-force Nash-equilibrium search** over all conversion subsets compared with the breakpoint solution; conservation (`sum payouts = net proceeds`) and monotonicity at every exit value |
| Schema | Constraint tests (`UNIQUE`, `CHECK`, foreign keys), migration idempotency, checksum tamper detection, transactional rollback of a failing migration |
| Boundary | Pydantic rejection matrix (unknown keys, bad types, out-of-range values), example file consistency |
| CLI | `CliRunner` end-to-end tests at a fixed console width |
| Test quality | The engine was mutation-checked: deliberately breaking pool top-up, SAFE regime selection, conversion, participation caps, seniority, pro-rata, liquidation multiple and the margin multiple each caused test failures |

## 8. Decision log

| # | Decision | Rationale |
|---|---|---|
| D1 | `Decimal` not `float` for money | Reproducible, auditable arithmetic; floats only at the Polars edge |
| D2 | Closed-form regime solver, not iteration | Exact, terminates, explains failures; iteration is kept only as a test oracle |
| D3 | Breakpoint waterfall, not best-response iteration | One scalar solve yields all conversion decisions; no ordering artifacts |
| D4 | Pydantic at the boundary, dataclasses inside | Keeps the core dependency-free and fast to import; validation lives in one place |
| D5 | One `signals` table with JSON payload | New data sources need no migration; typed columns for what is queried |
| D6 | `BIGINT` sequences over UUIDs | Polars-friendly, compact, deterministic ordering |
| D7 | Never `UPDATE` parent rows in helpers | Avoids DuckDB delete+insert vs foreign-key conflicts |
| D8 | DuckDB to Polars via cursor rows, not Arrow | No `pyarrow` dependency in Phase 1 |
| D9 | Source-agnostic SAFE conversion into shadow preferred | Matches how SAFEs actually convert and keeps the waterfall generic |
