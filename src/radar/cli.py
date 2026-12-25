"""``venture-ai company ...`` and ``venture-ai radar ...`` commands."""

import asyncio
import os
import re
from pathlib import Path
from typing import Annotated

import duckdb
import httpx
import typer
from rich.console import Console
from rich.markup import escape
from rich.panel import Panel
from rich.table import Table

from src import __version__
from src.core.database import DEFAULT_DB_PATH, RADAR_TARGET_TYPES, SECTORS, STAGES, Database
from src.radar.collectors.arxiv import ArxivCollector
from src.radar.collectors.github import GitHubCollector
from src.radar.collectors.huggingface import HuggingFaceCollector
from src.radar.collectors.sec import SecFormDCollector, normalise_cik
from src.radar.http import HttpError, RetryPolicy, ThrottledClient
from src.radar.models import Collector, CollectorError, utc_now
from src.radar.resolve import discover_github_orgs
from src.radar.runner import RunOutcome, run_collectors
from src.radar.scoring import (
    DEFAULT_WEIGHTS,
    SCORE_VERSION,
    load_metrics,
    score_companies,
    score_components,
)
from src.radar.store import (
    add_target,
    list_candidates,
    load_targets,
    propose_candidate,
    require_company_id,
    resolve_candidate,
)

company_app = typer.Typer(help="Manage the companies the radar tracks.", no_args_is_help=True)
radar_app = typer.Typer(help="Collect, score and review public signals.", no_args_is_help=True)
target_app = typer.Typer(help="Configure what to collect for a company.", no_args_is_help=True)
radar_app.add_typer(target_app, name="target")
console = Console()

SOURCES = ("github", "huggingface", "arxiv", "sec")
_REPO_PATTERN = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")

DbPathOption = Annotated[
    Path,
    typer.Option("--db-path", "-d", envvar="VENTURE_AI_DB", help="Path to the DuckDB file."),
]
ContactOption = Annotated[
    str | None,
    typer.Option(
        "--contact",
        envvar="VENTURE_AI_CONTACT",
        help="Contact email put in the User-Agent (required by SEC EDGAR; polite elsewhere).",
    ),
]


def _fail(message: str) -> typer.Exit:
    console.print(Panel(escape(message), title="Error", border_style="red"))
    return typer.Exit(code=1)


def _table(title: str, caption: str | None = None) -> Table:
    return Table(
        title=title,
        caption=caption,
        title_style="bold",
        header_style="bold cyan",
        caption_style="dim",
    )


def _number(value: float) -> str:
    if abs(value) >= 1e9:
        return f"{value / 1e9:,.2f}B"
    if abs(value) >= 1e6:
        return f"{value / 1e6:,.2f}M"
    if abs(value) >= 1e4:
        return f"{value / 1e3:,.1f}K"
    return f"{value:,.2f}".rstrip("0").rstrip(".") if value % 1 else f"{value:,.0f}"


# -- client construction (a seam for tests) --------------------------------------------------------


def make_client(
    contact: str, *, transport: httpx.AsyncBaseTransport | None = None
) -> ThrottledClient:
    """Build the production HTTP client: per-host rate limits and host-scoped credentials."""
    github_headers = {
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
    }
    if token := os.environ.get("GITHUB_TOKEN"):
        github_headers["Authorization"] = f"Bearer {token}"
    host_headers: dict[str, dict[str, str]] = {"api.github.com": github_headers}
    if hf_token := os.environ.get("HF_TOKEN"):
        host_headers["huggingface.co"] = {"Authorization": f"Bearer {hf_token}"}
    return ThrottledClient(
        user_agent=f"AlphaGraph-AI/{__version__} {contact}",
        transport=transport,
        intervals={
            "api.github.com": 0.25,
            "huggingface.co": 0.25,
            "export.arxiv.org": 3.0,
            "api.openalex.org": 0.15,
            # SEC allows 10 requests/second in total across hosts; two hosts at 4/s stay below
            "data.sec.gov": 0.25,
            "www.sec.gov": 0.25,
        },
        host_concurrency={"export.arxiv.org": 1},  # arXiv's terms: one connection at a time
        retry=RetryPolicy(base_delay=2.0),
        host_headers=host_headers,
    )


def _require_contact(contact: str | None) -> str:
    if not contact or "@" not in contact:
        raise _fail(
            "A contact email is required for live requests (SEC EDGAR rejects anonymous "
            "clients). Pass --contact you@example.com or set VENTURE_AI_CONTACT."
        )
    return contact.strip()


def _build_collectors(sources: list[str], contact: str) -> list[Collector]:
    chosen = sources or list(SOURCES)
    unknown = [source for source in chosen if source not in SOURCES]
    if unknown:
        raise typer.BadParameter(f"unknown source(s) {unknown}; choose from {list(SOURCES)}")
    available: dict[str, Collector] = {
        # GitHub answers 401 to anonymous stargazer requests, so velocity needs a token.
        "github": GitHubCollector(velocity=bool(os.environ.get("GITHUB_TOKEN"))),
        "huggingface": HuggingFaceCollector(),
        "arxiv": ArxivCollector(
            openalex_mailto=contact, openalex_api_key=os.environ.get("OPENALEX_API_KEY")
        ),
        "sec": SecFormDCollector(),
    }
    return [available[source] for source in SOURCES if source in chosen]


# -- company ---------------------------------------------------------------------------------------


@company_app.command("add")
def company_add(
    name: Annotated[str, typer.Argument(help="Company name.")],
    sector: Annotated[str, typer.Option(help=f"One of: {', '.join(SECTORS)}.")] = "other",
    stage: Annotated[str, typer.Option(help=f"One of: {', '.join(STAGES)}.")] = "seed",
    website: Annotated[str | None, typer.Option(help="Company website.")] = None,
    hq_country: Annotated[str | None, typer.Option(help="ISO 3166 alpha-2 code.")] = None,
    github_org: Annotated[str | None, typer.Option(help="GitHub organisation or user.")] = None,
    hf_org: Annotated[str | None, typer.Option(help="HuggingFace organisation.")] = None,
    sec_cik: Annotated[str | None, typer.Option(help="SEC CIK of the issuer.")] = None,
    db_path: DbPathOption = DEFAULT_DB_PATH,
) -> None:
    """Add a company (or find the existing one with that name)."""
    if sector not in SECTORS:
        raise typer.BadParameter(f"sector must be one of {list(SECTORS)}", param_hint="--sector")
    if stage not in STAGES:
        raise typer.BadParameter(f"stage must be one of {list(STAGES)}", param_hint="--stage")
    if sec_cik is not None:
        try:
            sec_cik = normalise_cik(sec_cik)[0]
        except CollectorError as error:
            raise typer.BadParameter(str(error), param_hint="--sec-cik") from error
    try:
        with Database(db_path) as db:
            db.migrate()
            existed = db.conn.execute("SELECT 1 FROM companies WHERE name = ?", [name]).fetchone()
            company_id = db.get_or_create_company(
                name,
                sector=sector,
                stage=stage,
                website=website,
                hq_country=hq_country,
                github_org=github_org,
                huggingface_org=hf_org,
                sec_cik=sec_cik,
            )
    except (duckdb.Error, OSError) as error:
        raise _fail(f"Could not add company: {error}") from error
    verb = "already exists" if existed else "added"
    console.print(f"[green]Company[/green] {escape(name)} {verb} (id {company_id}).")


@company_app.command("list")
def company_list(db_path: DbPathOption = DEFAULT_DB_PATH) -> None:
    """List tracked companies with their identifiers and signal counts."""
    try:
        with Database(db_path) as db:
            db.migrate()
            frame = db.query_df(
                "SELECT c.id, c.name, c.sector, c.stage, c.github_org, c.huggingface_org, "
                "c.sec_cik, "
                "(SELECT count(*) FROM radar_targets t WHERE t.company_id = c.id) AS targets, "
                "(SELECT count(*) FROM signals s WHERE s.company_id = c.id) AS signals "
                "FROM companies c ORDER BY c.id"
            )
    except (duckdb.Error, OSError) as error:
        raise _fail(f"Could not read companies: {error}") from error
    table = _table("Companies")
    for column in ("ID", "Name", "Sector", "Stage", "GitHub", "HuggingFace", "SEC CIK"):
        table.add_column(column)
    table.add_column("Targets", justify="right")
    table.add_column("Signals", justify="right")
    for row in frame.iter_rows(named=True):
        table.add_row(
            str(row["id"]),
            escape(str(row["name"])),
            str(row["sector"]),
            str(row["stage"]),
            str(row["github_org"] or "-"),
            str(row["huggingface_org"] or "-"),
            str(row["sec_cik"] or "-"),
            str(row["targets"]),
            str(row["signals"]),
        )
    console.print(table)


# -- radar target ----------------------------------------------------------------------------------


@target_app.command("add")
def target_add(
    company: Annotated[str, typer.Option("--company", "-c", help="Company name.")],
    target_type: Annotated[
        str, typer.Option("--type", "-t", help=f"One of: {', '.join(RADAR_TARGET_TYPES)}.")
    ],
    value: Annotated[str, typer.Argument(help="owner/repo, an arXiv search_query, an org, a CIK.")],
    db_path: DbPathOption = DEFAULT_DB_PATH,
) -> None:
    """Register something to collect (for example a repository or an arXiv query)."""
    if target_type not in RADAR_TARGET_TYPES:
        raise typer.BadParameter(
            f"type must be one of {list(RADAR_TARGET_TYPES)}", param_hint="--type"
        )
    if target_type == "github_repo" and not _REPO_PATTERN.match(value):
        raise typer.BadParameter("a GitHub repository must look like owner/repo")
    if target_type == "sec_cik":
        try:
            value = normalise_cik(value)[0]
        except CollectorError as error:
            raise typer.BadParameter(str(error)) from error
    try:
        with Database(db_path) as db:
            db.migrate()
            created = add_target(db, require_company_id(db, company), target_type, value)
    except ValueError as error:
        raise _fail(str(error)) from error
    except (duckdb.Error, OSError) as error:
        raise _fail(f"Could not add target: {error}") from error
    status = "added" if created else "already registered"
    console.print(f"[green]Target[/green] {target_type} {escape(value)} {status}.")


# -- radar run -------------------------------------------------------------------------------------


def _outcome_table(outcomes: list[RunOutcome]) -> Table:
    table = _table("Radar run")
    table.add_column("Company")
    table.add_column("Collector")
    table.add_column("Status")
    table.add_column("New", justify="right")
    table.add_column("Duplicate", justify="right")
    table.add_column("Detail")
    colours = {"ok": "green", "failed": "red", "skipped": "dim"}
    for item in outcomes:
        table.add_row(
            escape(item.company),
            item.collector,
            f"[{colours[item.status]}]{item.status}[/{colours[item.status]}]",
            str(item.inserted),
            str(item.duplicates),
            escape(item.detail),
        )
    return table


@radar_app.command("run")
def radar_run(
    company: Annotated[
        list[str] | None, typer.Option("--company", "-c", help="Limit to these companies.")
    ] = None,
    source: Annotated[
        list[str] | None,
        typer.Option("--source", "-s", help=f"Limit to these sources: {', '.join(SOURCES)}."),
    ] = None,
    concurrency: Annotated[int, typer.Option(min=1, max=32, help="Parallel jobs.")] = 4,
    contact: ContactOption = None,
    db_path: DbPathOption = DEFAULT_DB_PATH,
) -> None:
    """Collect signals for tracked companies and store them (idempotently)."""
    email = _require_contact(contact)
    collectors = _build_collectors(source or [], email)

    async def execute(db: Database) -> list[RunOutcome]:
        targets = load_targets(db, company)
        if not targets:
            return []
        async with make_client(email) as client:
            return await run_collectors(
                db, targets, collectors, client, now=utc_now(), concurrency=concurrency
            )

    try:
        with Database(db_path) as db:
            db.migrate()
            outcomes = asyncio.run(execute(db))
    except ValueError as error:
        raise _fail(str(error)) from error
    except (duckdb.Error, OSError) as error:
        raise _fail(f"Database error: {error}") from error
    if not outcomes:
        console.print(
            "[yellow]No companies to run. Add one with 'venture-ai company add'.[/yellow]"
        )
        return
    console.print(_outcome_table(outcomes))
    if any(item.status == "failed" for item in outcomes):
        raise typer.Exit(code=1)


# -- radar signals / runs / score ------------------------------------------------------------------


@radar_app.command("signals")
def radar_signals(
    company: Annotated[str | None, typer.Option("--company", "-c", help="Company name.")] = None,
    limit: Annotated[int, typer.Option(min=1, max=500, help="Rows to show.")] = 30,
    db_path: DbPathOption = DEFAULT_DB_PATH,
) -> None:
    """Show the most recent stored signals."""
    sql = (
        "SELECT c.name AS company, s.signal_type, s.source_ref, s.value, s.unit, s.observed_at "
        "FROM signals s JOIN companies c ON c.id = s.company_id "
    )
    params: list[object] = []
    if company:
        sql += "WHERE c.name = ? "
        params.append(company)
    sql += "ORDER BY s.observed_at DESC, s.id DESC LIMIT ?"
    params.append(limit)
    try:
        with Database(db_path) as db:
            db.migrate()
            frame = db.query_df(sql, params)
    except (duckdb.Error, OSError) as error:
        raise _fail(f"Could not read signals: {error}") from error
    table = _table("Latest signals")
    for column in ("Company", "Signal", "Reference"):
        table.add_column(column)
    table.add_column("Value", justify="right")
    table.add_column("Unit")
    table.add_column("Observed (UTC)")
    for row in frame.iter_rows(named=True):
        table.add_row(
            escape(str(row["company"])),
            str(row["signal_type"]),
            escape(str(row["source_ref"])),
            _number(float(row["value"])),
            str(row["unit"]),
            str(row["observed_at"])[:19],
        )
    console.print(table)


@radar_app.command("runs")
def radar_runs(
    limit: Annotated[int, typer.Option(min=1, max=200, help="Rows to show.")] = 20,
    db_path: DbPathOption = DEFAULT_DB_PATH,
) -> None:
    """Show the collector run log."""
    try:
        with Database(db_path) as db:
            db.migrate()
            frame = db.query_df(
                "SELECT r.id, c.name AS company, r.collector, r.status, r.started_at, "
                "r.signals_inserted, r.signals_duplicate, r.detail "
                "FROM collector_runs r JOIN companies c ON c.id = r.company_id "
                "ORDER BY r.id DESC LIMIT ?",
                [limit],
            )
    except (duckdb.Error, OSError) as error:
        raise _fail(f"Could not read runs: {error}") from error
    table = _table("Collector runs")
    table.add_column("ID", justify="right")
    for column in ("Company", "Collector", "Status", "Started (UTC)"):
        table.add_column(column)
    table.add_column("New", justify="right")
    table.add_column("Dup", justify="right")
    table.add_column("Detail")
    for row in frame.iter_rows(named=True):
        table.add_row(
            str(row["id"]),
            escape(str(row["company"])),
            str(row["collector"]),
            str(row["status"]),
            str(row["started_at"])[:19],
            str(row["signals_inserted"]),
            str(row["signals_duplicate"]),
            escape(str(row["detail"] or "")),
        )
    console.print(table)


@radar_app.command("score")
def radar_score(
    explain: Annotated[bool, typer.Option("--explain", help="Show every component.")] = False,
    db_path: DbPathOption = DEFAULT_DB_PATH,
) -> None:
    """Rank tracked companies by an explainable composite of their latest signals."""
    try:
        with Database(db_path) as db:
            db.migrate()
            metrics = load_metrics(db)
    except (duckdb.Error, OSError) as error:
        raise _fail(f"Could not read signals: {error}") from error
    components = score_components(metrics)
    summary = score_companies(components)
    if summary.is_empty():
        console.print("[yellow]No scoreable signals yet. Run 'venture-ai radar run'.[/yellow]")
        return
    table = _table(
        f"Radar score ({SCORE_VERSION})",
        "Percentile ranks within the tracked cohort, weighted over the signals that could be "
        "ranked (a metric needs at least 2 companies). Coverage = share of total weight ranked.",
    )
    table.add_column("#", justify="right")
    table.add_column("Company")
    table.add_column("Score", justify="right")
    table.add_column("Coverage", justify="right")
    table.add_column("Ranked / observed", justify="right")
    for rank, row in enumerate(summary.iter_rows(named=True), start=1):
        table.add_row(
            str(rank),
            escape(str(row["company"])),
            "n/a" if row["score"] is None else f"{row['score']:.1f}",
            f"{row['coverage'] * 100:.0f}%",
            f"{row['ranked']} / {row['signals']}",
        )
    console.print(table)
    smallest_cohort = min(int(row["min_cohort"]) for row in summary.iter_rows(named=True))
    if smallest_cohort < 3:
        console.print(
            "[yellow]Note:[/yellow] some signals have fewer than 3 companies in the cohort "
            "(fewer than 2 cannot be ranked at all); percentiles are only meaningful across "
            "several comparable companies."
        )
    if explain:
        detail = _table("Score components")
        detail.add_column("Company")
        detail.add_column("Signal")
        detail.add_column("Value", justify="right")
        detail.add_column("Percentile", justify="right")
        detail.add_column("Cohort", justify="right")
        detail.add_column("Weight", justify="right")
        for row in components.iter_rows(named=True):
            detail.add_row(
                escape(str(row["company"])),
                str(row["signal_type"]),
                _number(float(row["value"])),
                "-" if row["percentile"] is None else f"{row['percentile']:.1f}",
                str(row["cohort_size"]),
                f"{row['weight']:.2f}",
            )
        console.print(detail)
    console.print(f"[dim]Weights {SCORE_VERSION}: {dict(DEFAULT_WEIGHTS)}[/dim]")


# -- entity resolution -----------------------------------------------------------------------------


@radar_app.command("discover")
def radar_discover(
    company: Annotated[str, typer.Option("--company", "-c", help="Company name.")],
    min_score: Annotated[float, typer.Option(min=0.0, max=1.0)] = 0.5,
    contact: ContactOption = None,
    db_path: DbPathOption = DEFAULT_DB_PATH,
) -> None:
    """Search GitHub for the company's organisation and queue matches for review."""
    email = _require_contact(contact)

    async def execute(db: Database) -> int:
        company_id = require_company_id(db, company)
        row = db.conn.execute("SELECT website FROM companies WHERE id = ?", [company_id]).fetchone()
        website = str(row[0]) if row is not None and row[0] else None
        async with make_client(email) as client:
            found = await discover_github_orgs(client, company, website, min_score=min_score)
        queued = 0
        for candidate in found:
            if propose_candidate(
                db, company_id, candidate.source, candidate.external_id, candidate.score,
                candidate.reasons,
            ):
                queued += 1
        return queued

    try:
        with Database(db_path) as db:
            db.migrate()
            queued = asyncio.run(execute(db))
    except (ValueError, HttpError) as error:
        raise _fail(str(error)) from error
    except (duckdb.Error, OSError) as error:
        raise _fail(f"Database error: {error}") from error
    console.print(
        f"Queued [bold]{queued}[/bold] new candidate(s). Review them with "
        "'venture-ai radar candidates'."
    )


@radar_app.command("candidates")
def radar_candidates(
    status: Annotated[str, typer.Option(help="pending, confirmed, rejected or all.")] = "pending",
    db_path: DbPathOption = DEFAULT_DB_PATH,
) -> None:
    """List queued identifier matches awaiting human confirmation."""
    if status not in ("pending", "confirmed", "rejected", "all"):
        raise typer.BadParameter("status must be pending, confirmed, rejected or all")
    try:
        with Database(db_path) as db:
            db.migrate()
            candidates = list_candidates(db, None if status == "all" else status)
    except (duckdb.Error, OSError) as error:
        raise _fail(f"Could not read candidates: {error}") from error
    table = _table("Entity candidates")
    table.add_column("ID", justify="right")
    for column in ("Company", "Source", "Identifier"):
        table.add_column(column)
    table.add_column("Score", justify="right")
    table.add_column("Status")
    table.add_column("Why")
    for item in candidates:
        table.add_row(
            str(item.id),
            escape(item.company),
            item.source,
            escape(item.external_id),
            f"{float(item.score):.2f}",
            item.status,
            escape("; ".join(item.reasons)),
        )
    console.print(table)


def _resolve(candidate_id: int, db_path: Path, *, accept: bool) -> None:
    try:
        with Database(db_path) as db:
            db.migrate()
            item = resolve_candidate(db, candidate_id, accept=accept)
    except ValueError as error:
        raise _fail(str(error)) from error
    except (duckdb.Error, OSError) as error:
        raise _fail(f"Database error: {error}") from error
    verb = "Confirmed" if accept else "Rejected"
    console.print(
        f"{verb} candidate {item.id}: {escape(item.company)} -> {escape(item.external_id)}"
    )


@radar_app.command("confirm")
def radar_confirm(
    candidate_id: Annotated[int, typer.Argument(help="Candidate id from 'radar candidates'.")],
    db_path: DbPathOption = DEFAULT_DB_PATH,
) -> None:
    """Accept a candidate: its identifier becomes a radar target for the company."""
    _resolve(candidate_id, db_path, accept=True)


@radar_app.command("reject")
def radar_reject(
    candidate_id: Annotated[int, typer.Argument(help="Candidate id from 'radar candidates'.")],
    db_path: DbPathOption = DEFAULT_DB_PATH,
) -> None:
    """Reject a candidate; it will not be proposed again."""
    _resolve(candidate_id, db_path, accept=False)
