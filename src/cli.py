"""``venture-ai`` command line interface (Typer + Rich).

Commands
--------
init-db        Create or upgrade the local DuckDB database.
simulate-deal  Convert SAFEs, price a Series A and print cap table dilution and exit payouts.
stress-test    Show how AI gross margin (inference/GPU cost) re-rates the Series A.
"""

from decimal import Decimal
from pathlib import Path
from typing import Annotated

import duckdb
import typer
from pydantic import ValidationError
from rich.console import Console
from rich.markup import escape
from rich.panel import Panel
from rich.table import Table

from src import __version__
from src.core.database import DEFAULT_DB_PATH, Database, MigrationError
from src.core.persistence import save_simulation
from src.radar.cli import company_app, radar_app
from src.waterfall.engine import (
    build_share_classes,
    run_waterfall,
    simulate_deal,
    stress_test_gross_margins,
)
from src.waterfall.examples import EXAMPLE_DEAL_JSON
from src.waterfall.frames import GROUP_LABELS, GROUP_ORDER, group_payout_frame
from src.waterfall.models import (
    ZERO,
    DealSimulation,
    InvalidDealError,
    SeriesAResult,
    StressReport,
    WaterfallResult,
)
from src.waterfall.schemas import DealInput, load_deal_file, load_deal_json

app = typer.Typer(
    name="venture-ai",
    help="AlphaGraph-AI: local-first AI venture intelligence and deal-structuring engine.",
    no_args_is_help=True,
    add_completion=False,
)
console = Console()
app.add_typer(company_app, name="company")
app.add_typer(radar_app, name="radar")

DbPathOption = Annotated[
    Path,
    typer.Option(
        "--db-path",
        "-d",
        envvar="VENTURE_AI_DB",
        help="Path to the DuckDB database file.",
    ),
]
ExampleOption = Annotated[
    bool,
    typer.Option("--example", help="Use the bundled AI seed -> Series A example deal."),
]
InputOption = Annotated[
    Path | None,
    typer.Option(
        "--input",
        "-i",
        exists=True,
        dir_okay=False,
        readable=True,
        help="Path to a deal JSON file (see examples/sample_ai_seed_round.json).",
    ),
]


# --------------------------------------------------------------------------------------
# Formatting helpers
# --------------------------------------------------------------------------------------


def _num(value: Decimal | float) -> float:
    return float(value)


def usd(value: Decimal | float) -> str:
    return f"${_num(value):,.0f}"


def compact_usd(value: Decimal | float) -> str:
    number = _num(value)
    magnitude = abs(number)
    if magnitude >= 1e9:
        return f"${number / 1e9:,.2f}B"
    if magnitude >= 1e6:
        return f"${number / 1e6:,.2f}M"
    if magnitude >= 1e3:
        return f"${number / 1e3:,.1f}K"
    return f"${number:,.0f}"


def pct(value: Decimal | float, digits: int = 2) -> str:
    return f"{_num(value) * 100:.{digits}f}%"


def signed_pp(value: Decimal | float) -> str:
    number = _num(value)
    return f"{number:+.2f} pp"


def multiple(value: Decimal | float | None) -> str:
    return "-" if value is None else f"{_num(value):.2f}x"


def _fail(message: str) -> typer.Exit:
    console.print(Panel(escape(message), title="Error", border_style="red"))
    return typer.Exit(code=1)


# --------------------------------------------------------------------------------------
# Input loading
# --------------------------------------------------------------------------------------


def _load_deal(example: bool, input_path: Path | None) -> DealInput:
    if example == (input_path is not None):
        raise typer.BadParameter("provide exactly one of --example or --input")
    try:
        if example:
            return load_deal_json(EXAMPLE_DEAL_JSON)
        assert input_path is not None
        return load_deal_file(input_path)
    except ValidationError as error:
        lines = [
            f"{'.'.join(str(part) for part in item['loc']) or '<root>'}: {item['msg']}"
            for item in error.errors()
        ]
        raise _fail("Invalid deal file:\n" + "\n".join(lines)) from error
    except (OSError, UnicodeDecodeError) as error:
        raise _fail(f"Could not read deal file: {error}") from error


# --------------------------------------------------------------------------------------
# Renderers
# --------------------------------------------------------------------------------------


def _table(title: str, caption: str | None = None) -> Table:
    return Table(
        title=title,
        caption=caption,
        title_style="bold",
        header_style="bold cyan",
        caption_style="dim",
    )


def render_round_summary(result: SeriesAResult) -> None:
    scenario = result.scenario
    series_a = scenario.series_a
    table = _table(f"Series A pricing - {escape(scenario.company)}")
    table.add_column("Metric")
    table.add_column("Value", justify="right")
    table.add_row("Pre-money (headline, fully diluted)", usd(result.pre_money))
    table.add_row("New money", usd(result.new_money))
    table.add_row("Post-money (headline)", usd(result.post_money))
    table.add_row("Series A price per share", f"${result.price_per_share}")
    table.add_row(
        "Company Capitalization (post-SAFE, pre-A)",
        f"{result.company_capitalization_shares:,}",
    )
    table.add_row("Option pool top-up (shares)", f"{result.pool_top_up:,}")
    table.add_row(
        "Option pool after round",
        f"{result.post_pool_shares:,} ({pct(result.post_pool_pct)} vs target "
        f"{pct(series_a.target_pool_pct)})",
    )
    table.add_row("Series A shares issued", f"{result.series_a_shares:,}")
    table.add_row("Fully diluted shares post-round", f"{result.fully_diluted_post:,}")
    terms = series_a.terms
    preference = f"{terms.liquidation_multiple}x {terms.participation.value}"
    if terms.participation_cap_multiple is not None:
        preference += f" (cap {terms.participation_cap_multiple}x)"
    table.add_row("Liquidation terms", f"{preference}, seniority {terms.seniority}")
    console.print(table)


def render_safe_conversions(result: SeriesAResult) -> None:
    table = _table(
        "SAFE conversion at the Series A",
        "Conversion price = min(cap price, discount price, Series A price). "
        "Cap price = post-money cap / Company Capitalization.",
    )
    table.add_column("Holder")
    table.add_column("Invested", justify="right")
    table.add_column("Cap", justify="right")
    table.add_column("Disc.", justify="right")
    table.add_column("Binding")
    table.add_column("Conv. price", justify="right")
    table.add_column("Shares", justify="right")
    table.add_column("Pre-A %", justify="right")
    table.add_column("Post-A %", justify="right")
    table.add_column("Pro-rata $", justify="right")
    for item in result.safe_conversions:
        table.add_row(
            escape(item.holder),
            usd(item.investment),
            compact_usd(item.valuation_cap) if item.valuation_cap is not None else "uncapped",
            pct(item.discount, 0) if item.discount > ZERO else "-",
            item.binding,
            f"${item.conversion_price}",
            f"{item.shares:,}",
            pct(item.pre_round_ownership),
            pct(item.post_round_ownership),
            usd(item.pro_rata_investment) if item.pro_rata_investment > ZERO else "-",
        )
    console.print(table)


def render_cap_table(result: SeriesAResult) -> None:
    table = _table(
        "Cap table dilution",
        "Pre-A % is the post-SAFE Company Capitalization basis. "
        "Delta = change from post-SAFE to post-Series A (includes the pool top-up).",
    )
    table.add_column("Holder")
    table.add_column("Security")
    table.add_column("Before SAFEs", justify="right")
    table.add_column("Post-SAFE (pre-A)", justify="right")
    table.add_column("Post Series A", justify="right")
    table.add_column("Delta", justify="right")
    table.add_column("Shares (post)", justify="right")
    for row in result.cap_table:
        table.add_row(
            escape(row.holder),
            row.security,
            pct(row.pct_before_safes) if row.shares_before_safes else "-",
            pct(row.pct_pre_round) if row.shares_pre_round else "-",
            pct(row.pct_post_round),
            signed_pp(row.dilution_pp) if row.shares_pre_round else "new",
            f"{row.shares_post_round:,}",
        )
    table.add_section()
    table.add_row(
        "[bold]Total[/bold]",
        "",
        "100.00%",
        "100.00%",
        "100.00%",
        "",
        f"{result.fully_diluted_post:,}",
    )
    console.print(table)

    groups = _table("Ownership by group")
    groups.add_column("Group")
    groups.add_column("Before SAFEs", justify="right")
    groups.add_column("Post-SAFE (pre-A)", justify="right")
    groups.add_column("Post Series A", justify="right")
    groups.add_column("Delta", justify="right")
    for group in GROUP_ORDER:
        members = [row for row in result.cap_table if row.group == group]
        if not members:
            continue
        before = sum((row.pct_before_safes for row in members), ZERO)
        pre = result.group_pct_pre_round(group)
        post = result.group_pct_post(group)
        groups.add_row(
            GROUP_LABELS[group],
            pct(before) if before > ZERO else "-",
            pct(pre) if pre > ZERO else "-",
            pct(post),
            signed_pp((post - pre) * Decimal(100)) if pre > ZERO else "new",
        )
    console.print(groups)


def render_waterfall_summary(simulation: DealSimulation) -> None:
    frame = group_payout_frame(simulation.waterfalls)
    present = [group for group in GROUP_ORDER if group in frame.columns]
    table = _table(
        "Exit waterfall - payouts by holder group",
        "Net proceeds are after transaction costs and debt. MOIC = payout / cash invested.",
    )
    table.add_column("Exit value", justify="right")
    table.add_column("Net proceeds", justify="right")
    table.add_column("Common $/sh", justify="right")
    for group in present:
        table.add_column(GROUP_LABELS[group], justify="right")
    has_safe_moic = "moic_safe" in frame.columns
    has_a_moic = "moic_series_a" in frame.columns
    if has_safe_moic:
        table.add_column("SAFE MOIC", justify="right")
    if has_a_moic:
        table.add_column("Series A MOIC", justify="right")
    for row in frame.iter_rows(named=True):
        cells = [
            compact_usd(row["exit_value"]),
            compact_usd(row["net_proceeds"]),
            f"${row['common_price_per_share']:.4f}",
        ]
        cells.extend(compact_usd(row[group]) for group in present)
        if has_safe_moic:
            cells.append(multiple(row["moic_safe"]))
        if has_a_moic:
            cells.append(multiple(row["moic_series_a"]))
        table.add_row(*cells)
    console.print(table)


def render_holder_detail(result: WaterfallResult) -> None:
    treatments = {item.class_name: item.treatment for item in result.class_payouts}
    table = _table(
        f"Per-holder payouts at a {compact_usd(result.exit_value)} exit",
        f"Net proceeds {usd(result.net_proceeds)}; "
        f"common price per share ${float(result.common_price_per_share):.4f}.",
    )
    table.add_column("Holder")
    table.add_column("Class")
    table.add_column("Treatment")
    table.add_column("Shares", justify="right")
    table.add_column("Invested", justify="right")
    table.add_column("Payout", justify="right")
    table.add_column("MOIC", justify="right")
    table.add_column("% of net", justify="right")
    for item in result.holder_payouts:
        share_of_net = item.payout / result.net_proceeds if result.net_proceeds > ZERO else ZERO
        table.add_row(
            escape(item.holder),
            escape(item.class_name),
            treatments[item.class_name],
            f"{item.shares:,}",
            usd(item.invested) if item.invested > ZERO else "-",
            usd(item.payout),
            multiple(item.moic),
            pct(share_of_net),
        )
    console.print(table)


def render_stress(report: StressReport) -> None:
    economics = report.unit_economics
    table = _table(
        "AI unit-economics stress test - gross margin vs. valuation and dilution",
        f"ARR {usd(economics.arr)}; reference {pct(economics.reference_gross_margin, 0)} margin "
        f"at {economics.reference_arr_multiple}x ARR = "
        f"{compact_usd(report.reference_pre_money)} pre-money; "
        f"penalty exponent {economics.margin_penalty_exponent}. "
        "Raise size, SAFEs and pool target are held constant.",
    )
    table.add_column("Gross margin", justify="right")
    table.add_column("COGS per $1 rev", justify="right")
    table.add_column("EV / ARR", justify="right")
    table.add_column("EV / gross profit", justify="right")
    table.add_column("Pre-money", justify="right")
    table.add_column("ARR to hold ref. value", justify="right")
    table.add_column("Series A %", justify="right")
    table.add_column("Founders post %", justify="right")
    table.add_column("Founders vs ref.", justify="right")
    for item in report.scenarios:
        feasible = item.result is not None
        table.add_row(
            pct(item.gross_margin, 0),
            f"${float(item.cogs_per_revenue_dollar):.2f}",
            multiple(item.implied_arr_multiple),
            multiple(item.implied_gross_profit_multiple),
            compact_usd(item.implied_pre_money),
            compact_usd(item.arr_required_for_reference_valuation),
            pct(item.series_a_ownership) if item.series_a_ownership is not None else "infeasible",
            (
                pct(item.founders_post_ownership)
                if item.founders_post_ownership is not None
                else "infeasible"
            ),
            (
                signed_pp(item.founders_delta_vs_reference_pp)
                if item.founders_delta_vs_reference_pp is not None
                else "-"
            ),
            style=None if feasible else "red",
        )
    console.print(table)


# --------------------------------------------------------------------------------------
# Commands
# --------------------------------------------------------------------------------------


def _version_callback(value: bool) -> None:
    if value:
        console.print(f"venture-ai {__version__}")
        raise typer.Exit()


@app.callback()
def main(
    version: Annotated[
        bool,
        typer.Option(
            "--version",
            callback=_version_callback,
            is_eager=True,
            help="Show the version and exit.",
        ),
    ] = False,
) -> None:
    """AlphaGraph-AI command line."""


@app.command("init-db")
def init_db(db_path: DbPathOption = DEFAULT_DB_PATH) -> None:
    """Create the DuckDB database and apply all pending schema migrations."""
    try:
        with Database(db_path) as db:
            applied = db.migrate()
            version = db.schema_version()
            names = db.table_names(include_views=True)
            rows = [(name, len(db.columns(name)), db.count(name)) for name in names]
    except (MigrationError, duckdb.Error, OSError) as error:
        raise _fail(f"Could not initialise database at {db_path}: {error}") from error

    status = (
        f"applied migration(s): {', '.join(str(v) for v in applied)}"
        if applied
        else "already up to date"
    )
    console.print(
        Panel(
            f"[bold]{escape(str(db_path))}[/bold]\nSchema version {version} - {status}",
            title="Database ready",
            border_style="green",
        )
    )
    table = _table("Schema")
    table.add_column("Table / view")
    table.add_column("Columns", justify="right")
    table.add_column("Rows", justify="right")
    for name, columns, count in rows:
        table.add_row(name, str(columns), f"{count:,}")
    console.print(table)


@app.command("simulate-deal")
def simulate_deal_command(
    example: ExampleOption = False,
    input_path: InputOption = None,
    save: Annotated[
        bool,
        typer.Option("--save/--no-save", help="Persist the SAFEs and Series A to DuckDB."),
    ] = False,
    db_path: DbPathOption = DEFAULT_DB_PATH,
    detail_exit: Annotated[
        float,
        typer.Option(
            "--detail-exit",
            min=1.0,
            help="Exit value in USD for the per-holder payout table.",
        ),
    ] = 500_000_000.0,
) -> None:
    """Simulate SAFE conversion, the Series A and the exit waterfall."""
    deal = _load_deal(example, input_path)
    try:
        scenario = deal.to_scenario()
        assumptions = deal.to_exit_assumptions()
        economics = deal.to_unit_economics()
        simulation = simulate_deal(scenario, assumptions)
        detail = run_waterfall(
            build_share_classes(simulation.series_a, assumptions),
            Decimal(str(detail_exit)),
            debt=assumptions.debt,
            transaction_cost_pct=assumptions.transaction_cost_pct,
        )
        report = (
            stress_test_gross_margins(scenario, economics) if economics is not None else None
        )
    except InvalidDealError as error:
        raise _fail(f"Invalid deal: {error}") from error

    result = simulation.series_a
    console.print(
        Panel(
            f"[bold]{escape(scenario.company)}[/bold]\n"
            f"{len(scenario.safes)} stacked post-money SAFE(s) -> Series A of "
            f"{usd(result.new_money)} at {usd(result.pre_money)} pre-money",
            title="AlphaGraph-AI deal simulation",
            border_style="cyan",
        )
    )
    render_round_summary(result)
    if result.safe_conversions:
        render_safe_conversions(result)
    render_cap_table(result)
    render_waterfall_summary(simulation)
    render_holder_detail(detail)
    if report is not None:
        render_stress(report)

    if save:
        try:
            with Database(db_path) as db:
                db.migrate()
                saved = save_simulation(db, result)
        except (MigrationError, duckdb.Error, OSError) as error:
            raise _fail(f"Could not save to {db_path}: {error}") from error
        console.print(
            f"[green]Saved[/green] company #{saved.company_id}, {len(saved.safe_deal_ids)} SAFE "
            f"deal(s) and Series A deal #{saved.series_a_deal_id} to {escape(str(db_path))}"
        )


@app.command("stress-test")
def stress_test_command(
    example: ExampleOption = False,
    input_path: InputOption = None,
) -> None:
    """Stress-test the Series A against AI gross-margin assumptions."""
    deal = _load_deal(example, input_path)
    try:
        scenario = deal.to_scenario()
        economics = deal.to_unit_economics()
        if economics is None:
            raise _fail("The deal file has no 'unit_economics' section to stress-test.")
        report = stress_test_gross_margins(scenario, economics)
    except InvalidDealError as error:
        raise _fail(f"Invalid deal: {error}") from error
    render_stress(report)
    for item in report.scenarios:
        if item.note:
            console.print(f"[yellow]Note:[/yellow] {escape(item.note)}")


if __name__ == "__main__":
    app()
