# AlphaGraph-AI (`venture-ai-engine`) - Architecture Blueprint

> **Status:** Phases 1 (deal engine) and 2 (signal radar) are implemented and tested in this
> repository. Phase 3 (IC swarm and MCP server) is specified here as a design contract and does not
> exist in code yet. Section 4.3 records what Phase 2 actually does, where it deviates from the
> original design, and how each data source was verified.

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

## 4. Phase 2 - Async Signal Radar (implemented)

### 4.1 Sources and what each contributes

| Source | Endpoints used | Signals | Politeness and notes |
|---|---|---|---|
| GitHub | `GET /repos/{owner}/{repo}`; `GET /orgs/{org}/repos` (falls back to `/users/{user}/repos`); `GET /repos/{owner}/{repo}/stargazers` with `Accept: application/vnd.github.star+json` | `github_stars`; `github_stars_velocity` (stars per week over a 7-day window) | `GITHUB_TOKEN` is required for velocity: the stargazers endpoint answers `401 Requires authentication` to anonymous requests, so without a token only stars are collected. Anonymous access is also limited to 60 requests/hour per IP address, shared with everyone behind it. Honours `Retry-After` and `X-RateLimit-*`. Velocity walks stargazer pages from newest to oldest and is capped at 10 pages per repository; a capped result is flagged as a lower bound. The listing order is detected from the first page read. |
| HuggingFace | `GET /api/models` and `/api/datasets` with `author`, `sort=downloads`, `direction=-1`, `limit`, `expand[]=downloads`, `expand[]=likes` | `hf_downloads` (the Hub's rolling 30-day counter) and `hf_likes`, per repository | Optional `HF_TOKEN`. The trend across repeated snapshots matters more than the absolute number. |
| arXiv | `GET export.arxiv.org/api/query` (Atom) with `search_query`, `sortBy=submittedDate`, `sortOrder=descending`, `max_results` | `arxiv_papers` (papers submitted in the last 365 days, per configured query) | arXiv's terms ask for one request every three seconds and one connection at a time; both are enforced. XML that declares a DTD is refused. |
| OpenAlex | `GET api.openalex.org/works/doi:10.48550/arXiv.<id>?select=id,cited_by_count` | `arxiv_citations` (sum over the recent papers found above) | arXiv publishes no citation counts, but every arXiv paper has a DataCite DOI that OpenAlex indexes. Optional `OPENALEX_API_KEY` raises the daily budget. |
| SEC EDGAR | `GET data.sec.gov/submissions/CIK##########.json`, then each `D` / `D/A` filing's `primary_doc.xml` under `www.sec.gov/Archives/edgar/data/...` | `sec_form_d` (amount sold; payload holds accession number, offering size, date of first sale, investor count, industry, related persons) | A declared `User-Agent` with a contact email is mandatory. EDGAR allows 10 requests per second in total, so each of the two SEC hosts is held to 4 per second. The company's CIK must be configured. |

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
* **Scoring:** mid-rank percentiles within the tracked cohort, weighted over the signals each
  company actually has, with every component shown (section 4.3). Scores are not stored: they are
  a pure function of the stored signals and the versioned weights.
* **Testing:** collectors run against fixtures through an injected `httpx` transport and a fake
  clock (no network in CI); tests assert exact backoff schedules, idempotent re-ingestion and
  credential scoping.
* **Compliance:** official APIs only; tokens from environment variables, never stored in DuckDB;
  every request carries an identifying `User-Agent`.

### 4.3 Implementation notes

**Modules** (`src/radar/`)

| Module | Responsibility |
|---|---|
| `http.py` | `ThrottledClient`: per-host minimum request spacing, per-host concurrency caps, retries with exponential backoff and jitter, `Retry-After` and `X-RateLimit-Reset` handling (a wait longer than the limit raises instead of sleeping), host-scoped credentials. Clock, sleep and random source are injectable. |
| `models.py` | `RawSignal` (validated against the schema's allowed types and sources), `CompanyTarget`, the `Collector` protocol, `CollectorError`. |
| `collectors/` | `github.py`, `huggingface.py`, `arxiv.py`, `openalex.py`, `sec.py`. Each returns signals plus warnings; each exposes `applies_to(target)` so companies without the right identifier are skipped. |
| `runner.py` | Runs every applicable (company, collector) pair concurrently under a semaphore. One failing pair never affects the others; every outcome is written to `collector_runs`. |
| `store.py` | Idempotent signal inserts (`ON CONFLICT DO NOTHING ... RETURNING id`), target management, the run log and the candidate queue. |
| `resolve.py` | Deterministic, explainable scoring of possible identifier matches (name similarity 60%, website match 40%) plus GitHub organisation discovery. |
| `scoring.py` | Explainable company scoring from stored signals. |
| `cli.py` | The `company` and `radar` command groups. |

**Storage added by migration 4:** `radar_targets` (what to collect for a company: repositories,
arXiv queries, organisations, CIKs), `collector_runs` (observability: status, counts, warnings and
errors per run) and `entity_candidates` (the human-review queue). The existing tables were not
altered.

**Scoring `v1`.** For each company and signal type, take the latest observation per reference
(per repository, query or filing) and aggregate: `sum` for counters, `max` for `sec_form_d`
(amendments restate cumulative amounts, so summing would double count). Each metric becomes a
mid-rank percentile within the cohort, `(average_rank - 0.5) / n * 100`, where ties share a value.
A metric that fewer than two companies have cannot be ranked: it is shown but not scored, because
a comparison with nobody carries no information (an earlier draft scored such metrics a neutral
50, which dragged every company with exclusive data toward the middle and inverted a clear
ranking; a regression test now guards this). The composite is the weighted mean of the percentiles
over the signals that could be ranked, `coverage` reports the share of total weight that was
ranked, and a company with nothing rankable has no score. Weights: star velocity 0.30,
HuggingFace downloads 0.20, SEC Form D 0.15, GitHub stars 0.10, arXiv papers 0.10, arXiv
citations 0.10, HuggingFace likes 0.05. Percentiles are relative; interpret scores only across
several comparable companies.

**Deviations from the original design**

* *Conditional requests (ETag / `If-None-Match`) are not implemented.* Every run fetches fresh
  data; the rate limiters bound the cost.
* *Citations are stored with `source = 'arxiv'`* and `payload.provider = 'openalex'`, because the
  `signals.source` check constraint has no OpenAlex value and DuckDB cannot alter a check
  constraint in place.
* *Scoring uses percentiles, not robust z-scores,* because cohorts are small at first and
  percentiles are easier to explain. Sector and age cohorts are not yet used.
* *Entity discovery covers GitHub organisations only.* HuggingFace organisations and SEC CIKs are
  attached with `venture-ai radar target add`; there is no reliable name search for private SEC
  issuers.
* *Velocity is bounded.* At most 10 stargazer pages are read per repository; hitting the cap marks
  the value as a lower bound.
* *Velocity is optional and never costs the stars.* A live run showed that velocity needs
  authentication and that an early version discarded already-fetched star counts when it failed.
  Now a velocity failure becomes a warning, a 401, 403 or rate limit stops further velocity
  attempts for that run, and the star counts are always kept. Errors carry the server's own
  message so such failures are self-explanatory.
* *`arxiv_papers` counts one company's queries independently.* Overlapping queries double count
  shared papers; keep them disjoint.

**Verification status by source.** All five collectors are covered by offline tests. How much
further each was checked:

| Source | Beyond the offline tests |
|---|---|
| GitHub | **Run live, anonymously (Google Colab):** the organisation repository listing worked and the stargazers endpoint answered `401 Requires authentication`, which was reproduced from a second network. That finding changed the design: velocity is now collected only with a token, and a velocity failure no longer discards the stars. Velocity *with* a token has not been run live yet. |
| HuggingFace | **Run live (Google Colab, 2026-12-24):** models and datasets of the `huggingface` organisation were listed and 78 signals were stored, with plausible values. Query parameters had also been checked against the Hub documentation. |
| arXiv | Rate and single-connection rules checked against arXiv's terms of use. Not run live. |
| OpenAlex | Lookup form (`doi:` prefix, `select`, optional key) checked against OpenAlex's documentation. Not run live. |
| SEC EDGAR | User-Agent, rate ceiling and the submissions endpoint checked against SEC documentation. The Form D XML field names come from the published schema as the author knows it; the element-level specification could not be opened, so they are the least verified part. A missing or non-numeric field produces a warning in the run log, never a wrong number. |

The test fixtures under `tests/fixtures/` are hand-built from the documented formats, not
recordings of live responses. The first live run may reveal differences; if it does, add the real
(redacted) response as a fixture and extend the parser tests.

**Command reference**

| Command | Purpose |
|---|---|
| `venture-ai company add NAME [--sector --stage --website --github-org --hf-org --sec-cik]` | Add a tracked company |
| `venture-ai company list` | List companies with identifiers and signal counts |
| `venture-ai radar target add --company NAME --type TYPE VALUE` | Register a repository (`owner/repo`), arXiv query, organisation or CIK |
| `venture-ai radar run [--company NAME] [--source github\|huggingface\|arxiv\|sec] --contact EMAIL` | Collect and store signals; exits non-zero if any collector failed |
| `venture-ai radar signals / runs / score [--explain]` | Inspect stored signals, the run log, and the explainable ranking |
| `venture-ai radar discover --company NAME` | Search GitHub for the company's organisation and queue matches |
| `venture-ai radar candidates / confirm ID / reject ID` | Review the queue; confirming registers the identifier as a target |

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

## 7. Verification strategy

| Layer | Technique |
|---|---|
| SAFE math | Hand-derived closed-form cases; **definitional invariants** taken straight from the SAFE (a cap-converting SAFE owns `I/C` of Company Capitalization; Series A investors own `N/(P+N)`; post-round pool equals target); regime tests (cap vs discount vs standard) |
| Pricing solver | Cross-check against an **independent** floating-point damped fixed-point solver across several pre-money / pool combinations |
| Waterfall | Hand-derived 1x / participating / capped / multiple / seniority / pari passu cases; **brute-force Nash-equilibrium search** over all conversion subsets compared with the breakpoint solution; conservation (`sum payouts = net proceeds`) and monotonicity at every exit value |
| Schema | Constraint tests (`UNIQUE`, `CHECK`, foreign keys), migration idempotency, checksum tamper detection, transactional rollback of a failing migration |
| Boundary | Pydantic rejection matrix (unknown keys, bad types, out-of-range values), example file consistency |
| CLI | `CliRunner` end-to-end tests at a fixed console width |
| Test quality | The engine was mutation-checked: deliberately breaking pool top-up, SAFE regime selection, conversion, participation caps, seniority, pro-rata, liquidation multiple and the margin multiple each caused test failures |
| Radar HTTP layer | Exact sleep schedules under a fake clock: per-host spacing, exponential backoff with jitter bounds, `Retry-After` (seconds and HTTP date), GitHub rate-limit reset, refusal to wait beyond the limit, retry exhaustion, per-host concurrency caps, and proof that credentials are sent only to their own host |
| Collectors | Offline against fixtures through an injected transport: pagination and window arithmetic, both stargazer orderings checked against ground truth, truncation flags, partial failures as warnings, defensive XML parsing (namespaces, `Indefinite` amounts, DTD refusal) |
| Storage and runner | Re-running with the same timestamp inserts nothing; a later run adds new observations; one failing collector does not affect others; concurrency is bounded; unexpected exceptions are logged, not raised |
| Scoring | Percentiles and composites checked against hand-computed values; ties, cohorts of one, empty input and determinism |
| Live services | See section 4.3: HuggingFace verified live; GitHub verified for stars only; arXiv, OpenAlex and SEC not yet |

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
| D10 | `httpx.AsyncClient` behind a small `ThrottledClient` | Politeness (spacing, caps, backoff) lives in one tested place; collectors stay simple |
| D11 | Inject clock, sleep and transport | Timing behaviour is asserted exactly instead of waited for; no network in CI |
| D12 | Idempotency in the database (`UNIQUE` + `ON CONFLICT DO NOTHING`) | Safe to re-run or resume; the database is the single source of truth |
| D13 | Identifier matches are queued for a human, never auto-linked | A wrong merge poisons every downstream score |
| D14 | Scores are computed, not stored | Reproducible from stored signals and versioned weights; nothing to go stale |
| D15 | Reject XML that declares a DTD instead of adding a dependency | The services involved never need entities; removes the class of attack cheaply |
| D16 | Cap in-flight requests per host, not just spacing | arXiv's terms require one connection at a time; spacing alone cannot guarantee that |
| D17 | An optional signal's failure never discards a required one | The first live run lost already-fetched star counts when velocity (which needs authentication) failed |
