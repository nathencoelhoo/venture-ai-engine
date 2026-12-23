"""DuckDB storage: connection management, versioned migrations and typed insert helpers.

Design notes (see DESIGN.md section 2):

* Migrations are ordered, immutable SQL scripts. Each runs inside a single transaction together
  with its bookkeeping row, so a failed migration leaves no partial schema behind.
* The SHA-256 checksum of every applied migration is stored and re-verified on each ``migrate``;
  editing history is detected instead of silently diverging.
* Identifiers come from sequences (``BIGINT``) rather than UUIDs so frames stay Polars-friendly.
"""

import hashlib
import json
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import date, datetime
from decimal import Decimal
from pathlib import Path
from types import TracebackType
from typing import Any, Self

import duckdb
import polars as pl

DEFAULT_DB_PATH = Path("data/venture_ai.duckdb")

SECTORS = (
    "foundation_model",
    "ai_infrastructure",
    "ai_application",
    "developer_tools",
    "robotics",
    "ai_security",
    "data_platform",
    "other",
)
STAGES = (
    "pre_seed",
    "seed",
    "series_a",
    "series_b",
    "growth",
    "public",
    "acquired",
    "defunct",
)
SIGNAL_TYPES = (
    "github_stars",
    "github_stars_velocity",
    "hf_downloads",
    "hf_likes",
    "arxiv_papers",
    "arxiv_citations",
    "sec_form_d",
)
SIGNAL_SOURCES = ("github", "huggingface", "arxiv", "sec_edgar", "manual")
DEAL_TYPES = ("safe", "priced_round")
DEAL_STATUSES = ("modeled", "term_sheet", "closed", "passed")
PARTICIPATION_TYPES = ("none", "full", "capped")
RECOMMENDATIONS = ("strong_pass", "pass", "watch", "invest", "strong_invest")

CORE_TABLES = ("companies", "founders", "signals", "deals", "ic_memos")
RADAR_TABLES = ("radar_targets", "collector_runs", "entity_candidates")
VIEWS = ("v_latest_signals", "v_company_funding")

RADAR_TARGET_TYPES = ("github_org", "github_repo", "huggingface_org", "sec_cik", "arxiv_query")
CANDIDATE_SOURCES = ("github_org", "huggingface_org", "sec_cik")
CANDIDATE_STATUSES = ("pending", "confirmed", "rejected")
RUN_STATUSES = ("ok", "failed")


def _in_list(values: Sequence[str]) -> str:
    return ", ".join(f"'{value}'" for value in values)


class MigrationError(RuntimeError):
    """Raised when a migration fails, or when the database history does not match the code."""


@dataclass(frozen=True, slots=True)
class Migration:
    version: int
    name: str
    statements: tuple[str, ...]

    @property
    def checksum(self) -> str:
        payload = "\n;\n".join(statement.strip() for statement in self.statements)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()


MIGRATIONS: tuple[Migration, ...] = (
    Migration(
        version=1,
        name="core_entities",
        statements=(
            "CREATE SEQUENCE IF NOT EXISTS seq_companies START 1",
            "CREATE SEQUENCE IF NOT EXISTS seq_founders START 1",
            "CREATE SEQUENCE IF NOT EXISTS seq_signals START 1",
            "CREATE SEQUENCE IF NOT EXISTS seq_deals START 1",
            "CREATE SEQUENCE IF NOT EXISTS seq_ic_memos START 1",
            f"""
            CREATE TABLE companies (
                id BIGINT PRIMARY KEY DEFAULT nextval('seq_companies'),
                name VARCHAR NOT NULL UNIQUE CHECK (length(trim(name)) > 0),
                legal_name VARCHAR,
                website VARCHAR,
                description VARCHAR,
                hq_country VARCHAR CHECK (hq_country IS NULL OR length(hq_country) = 2),
                sector VARCHAR NOT NULL DEFAULT 'other' CHECK (sector IN ({_in_list(SECTORS)})),
                stage VARCHAR NOT NULL DEFAULT 'pre_seed' CHECK (stage IN ({_in_list(STAGES)})),
                founded_year INTEGER CHECK (
                    founded_year IS NULL OR (founded_year >= 1950 AND founded_year <= 2100)
                ),
                github_org VARCHAR,
                huggingface_org VARCHAR,
                sec_cik VARCHAR,
                created_at TIMESTAMP NOT NULL DEFAULT current_timestamp,
                updated_at TIMESTAMP NOT NULL DEFAULT current_timestamp
            )
            """,
            """
            CREATE TABLE founders (
                id BIGINT PRIMARY KEY DEFAULT nextval('seq_founders'),
                company_id BIGINT NOT NULL REFERENCES companies (id),
                full_name VARCHAR NOT NULL CHECK (length(trim(full_name)) > 0),
                role VARCHAR NOT NULL DEFAULT 'founder',
                is_technical BOOLEAN NOT NULL DEFAULT FALSE,
                github_handle VARCHAR,
                linkedin_url VARCHAR,
                scholar_id VARCHAR,
                prior_orgs JSON,
                equity_pct DECIMAL(7, 4) CHECK (
                    equity_pct IS NULL OR (equity_pct >= 0 AND equity_pct <= 100)
                ),
                created_at TIMESTAMP NOT NULL DEFAULT current_timestamp,
                UNIQUE (company_id, full_name)
            )
            """,
        ),
    ),
    Migration(
        version=2,
        name="signals_and_deals",
        statements=(
            f"""
            CREATE TABLE signals (
                id BIGINT PRIMARY KEY DEFAULT nextval('seq_signals'),
                company_id BIGINT NOT NULL REFERENCES companies (id),
                signal_type VARCHAR NOT NULL CHECK (signal_type IN ({_in_list(SIGNAL_TYPES)})),
                source VARCHAR NOT NULL CHECK (source IN ({_in_list(SIGNAL_SOURCES)})),
                source_ref VARCHAR NOT NULL DEFAULT '',
                value DOUBLE NOT NULL,
                unit VARCHAR NOT NULL,
                window_days INTEGER CHECK (window_days IS NULL OR window_days > 0),
                observed_at TIMESTAMP NOT NULL,
                payload JSON,
                created_at TIMESTAMP NOT NULL DEFAULT current_timestamp,
                UNIQUE (company_id, signal_type, source_ref, observed_at)
            )
            """,
            f"""
            CREATE TABLE deals (
                id BIGINT PRIMARY KEY DEFAULT nextval('seq_deals'),
                company_id BIGINT NOT NULL REFERENCES companies (id),
                deal_type VARCHAR NOT NULL CHECK (deal_type IN ({_in_list(DEAL_TYPES)})),
                round_label VARCHAR NOT NULL CHECK (length(trim(round_label)) > 0),
                status VARCHAR NOT NULL DEFAULT 'modeled'
                    CHECK (status IN ({_in_list(DEAL_STATUSES)})),
                investor_name VARCHAR,
                amount_usd DECIMAL(20, 2) NOT NULL CHECK (amount_usd > 0),
                valuation_cap_usd DECIMAL(20, 2) CHECK (
                    valuation_cap_usd IS NULL OR valuation_cap_usd > 0
                ),
                discount_rate DECIMAL(7, 6) CHECK (
                    discount_rate IS NULL OR (discount_rate >= 0 AND discount_rate < 1)
                ),
                pro_rata_right BOOLEAN NOT NULL DEFAULT FALSE,
                pre_money_usd DECIMAL(20, 2) CHECK (pre_money_usd IS NULL OR pre_money_usd > 0),
                post_money_usd DECIMAL(20, 2) CHECK (post_money_usd IS NULL OR post_money_usd > 0),
                price_per_share DECIMAL(18, 6) CHECK (
                    price_per_share IS NULL OR price_per_share > 0
                ),
                liquidation_multiple DECIMAL(8, 4) CHECK (
                    liquidation_multiple IS NULL OR liquidation_multiple > 0
                ),
                participation VARCHAR CHECK (
                    participation IS NULL OR participation IN ({_in_list(PARTICIPATION_TYPES)})
                ),
                option_pool_target_pct DECIMAL(7, 6) CHECK (
                    option_pool_target_pct IS NULL
                    OR (option_pool_target_pct >= 0 AND option_pool_target_pct < 1)
                ),
                closed_on DATE,
                terms JSON,
                created_at TIMESTAMP NOT NULL DEFAULT current_timestamp,
                CHECK (
                    deal_type <> 'priced_round'
                    OR (
                        pre_money_usd IS NOT NULL
                        AND post_money_usd IS NOT NULL
                        AND price_per_share IS NOT NULL
                    )
                ),
                CHECK (
                    deal_type <> 'safe'
                    OR (pre_money_usd IS NULL AND post_money_usd IS NULL
                        AND price_per_share IS NULL)
                )
            )
            """,
        ),
    ),
    Migration(
        version=3,
        name="ic_memos_and_views",
        statements=(
            f"""
            CREATE TABLE ic_memos (
                id BIGINT PRIMARY KEY DEFAULT nextval('seq_ic_memos'),
                company_id BIGINT NOT NULL REFERENCES companies (id),
                deal_id BIGINT REFERENCES deals (id),
                version INTEGER NOT NULL DEFAULT 1 CHECK (version >= 1),
                title VARCHAR NOT NULL CHECK (length(trim(title)) > 0),
                recommendation VARCHAR NOT NULL
                    CHECK (recommendation IN ({_in_list(RECOMMENDATIONS)})),
                conviction_score DECIMAL(4, 2) CHECK (
                    conviction_score IS NULL OR (conviction_score >= 0 AND conviction_score <= 10)
                ),
                thesis_md VARCHAR NOT NULL,
                bull_case_md VARCHAR,
                bear_case_md VARCHAR,
                moat_scores JSON,
                risks JSON,
                author VARCHAR NOT NULL DEFAULT 'alphagraph',
                model_name VARCHAR,
                created_at TIMESTAMP NOT NULL DEFAULT current_timestamp,
                UNIQUE (company_id, version)
            )
            """,
            """
            CREATE OR REPLACE VIEW v_latest_signals AS
            SELECT
                company_id, signal_type, source, source_ref, value, unit, window_days,
                observed_at
            FROM signals
            QUALIFY row_number() OVER (
                PARTITION BY company_id, signal_type
                ORDER BY observed_at DESC, id DESC
            ) = 1
            """,
            """
            CREATE OR REPLACE VIEW v_company_funding AS
            SELECT
                c.id AS company_id,
                c.name AS company,
                coalesce(sum(CASE WHEN d.deal_type = 'safe' THEN d.amount_usd END), 0) AS safe_usd,
                coalesce(
                    sum(CASE WHEN d.deal_type = 'priced_round' THEN d.amount_usd END), 0
                ) AS priced_usd,
                count(d.id) AS deal_count
            FROM companies AS c
            LEFT JOIN deals AS d ON d.company_id = c.id
            GROUP BY c.id, c.name
            """,
        ),
    ),
    Migration(
        version=4,
        name="radar_tables",
        statements=(
            "CREATE SEQUENCE IF NOT EXISTS seq_radar_targets START 1",
            "CREATE SEQUENCE IF NOT EXISTS seq_collector_runs START 1",
            "CREATE SEQUENCE IF NOT EXISTS seq_entity_candidates START 1",
            f"""
            CREATE TABLE radar_targets (
                id BIGINT PRIMARY KEY DEFAULT nextval('seq_radar_targets'),
                company_id BIGINT NOT NULL REFERENCES companies (id),
                target_type VARCHAR NOT NULL
                    CHECK (target_type IN ({_in_list(RADAR_TARGET_TYPES)})),
                value VARCHAR NOT NULL CHECK (length(trim(value)) > 0),
                created_at TIMESTAMP NOT NULL DEFAULT current_timestamp,
                UNIQUE (company_id, target_type, value)
            )
            """,
            f"""
            CREATE TABLE collector_runs (
                id BIGINT PRIMARY KEY DEFAULT nextval('seq_collector_runs'),
                company_id BIGINT NOT NULL REFERENCES companies (id),
                collector VARCHAR NOT NULL CHECK (length(trim(collector)) > 0),
                status VARCHAR NOT NULL CHECK (status IN ({_in_list(RUN_STATUSES)})),
                started_at TIMESTAMP NOT NULL,
                finished_at TIMESTAMP NOT NULL,
                signals_inserted INTEGER NOT NULL DEFAULT 0 CHECK (signals_inserted >= 0),
                signals_duplicate INTEGER NOT NULL DEFAULT 0 CHECK (signals_duplicate >= 0),
                detail VARCHAR,
                CHECK (finished_at >= started_at)
            )
            """,
            f"""
            CREATE TABLE entity_candidates (
                id BIGINT PRIMARY KEY DEFAULT nextval('seq_entity_candidates'),
                company_id BIGINT NOT NULL REFERENCES companies (id),
                source VARCHAR NOT NULL CHECK (source IN ({_in_list(CANDIDATE_SOURCES)})),
                external_id VARCHAR NOT NULL CHECK (length(trim(external_id)) > 0),
                score DECIMAL(5, 4) NOT NULL CHECK (score >= 0 AND score <= 1),
                reasons JSON,
                status VARCHAR NOT NULL DEFAULT 'pending'
                    CHECK (status IN ({_in_list(CANDIDATE_STATUSES)})),
                created_at TIMESTAMP NOT NULL DEFAULT current_timestamp,
                resolved_at TIMESTAMP,
                UNIQUE (company_id, source, external_id)
            )
            """,
        ),
    ),
)


def _json_or_none(value: Any) -> str | None:
    if value is None:
        return None
    return json.dumps(value, sort_keys=True, default=str)


class Database:
    """A DuckDB database with migration management.

    Use as a context manager::

        with Database("data/venture_ai.duckdb") as db:
            db.migrate()
    """

    def __init__(
        self,
        path: str | Path = DEFAULT_DB_PATH,
        *,
        migrations: Sequence[Migration] = MIGRATIONS,
        read_only: bool = False,
    ) -> None:
        self.path = str(path)
        versions = [migration.version for migration in migrations]
        if any(later <= earlier for earlier, later in zip(versions, versions[1:], strict=False)):
            raise MigrationError("migration versions must be unique and ascending")
        self.migrations = tuple(migrations)
        if self.path != ":memory:":
            Path(self.path).expanduser().parent.mkdir(parents=True, exist_ok=True)
        self.conn: duckdb.DuckDBPyConnection = duckdb.connect(self.path, read_only=read_only)

    # -- lifecycle ---------------------------------------------------------------------

    def close(self) -> None:
        self.conn.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()

    # -- migrations --------------------------------------------------------------------

    def _ensure_migration_table(self) -> None:
        self.conn.execute(
            """
            CREATE TABLE IF NOT EXISTS schema_migrations (
                version INTEGER PRIMARY KEY,
                name VARCHAR NOT NULL,
                checksum VARCHAR NOT NULL,
                applied_at TIMESTAMP NOT NULL DEFAULT current_timestamp
            )
            """
        )

    def applied_migrations(self) -> list[tuple[int, str, str]]:
        """Return ``(version, name, checksum)`` for every applied migration, ascending."""
        self._ensure_migration_table()
        rows = self.conn.execute(
            "SELECT version, name, checksum FROM schema_migrations ORDER BY version"
        ).fetchall()
        return [(int(row[0]), str(row[1]), str(row[2])) for row in rows]

    def schema_version(self) -> int:
        """Highest applied migration version, or 0 for an empty database."""
        applied = self.applied_migrations()
        return applied[-1][0] if applied else 0

    def migrate(self) -> list[int]:
        """Apply all pending migrations; return the versions applied by this call."""
        known = {migration.version: migration for migration in self.migrations}
        applied = {version: checksum for version, _, checksum in self.applied_migrations()}

        unknown = sorted(set(applied) - set(known))
        if unknown:
            raise MigrationError(
                f"database has migration(s) {unknown} that this build does not know about; "
                "upgrade the application before opening this database"
            )
        for version, checksum in applied.items():
            if known[version].checksum != checksum:
                raise MigrationError(
                    f"checksum mismatch for migration {version} ({known[version].name}): "
                    "an applied migration was modified"
                )

        newly_applied: list[int] = []
        for migration in self.migrations:
            if migration.version in applied:
                continue
            self._apply(migration)
            newly_applied.append(migration.version)
        return newly_applied

    def _apply(self, migration: Migration) -> None:
        self.conn.execute("BEGIN TRANSACTION")
        try:
            for statement in migration.statements:
                self.conn.execute(statement)
            self.conn.execute(
                "INSERT INTO schema_migrations (version, name, checksum) VALUES (?, ?, ?)",
                [migration.version, migration.name, migration.checksum],
            )
            self.conn.execute("COMMIT")
        except Exception as error:
            self.conn.execute("ROLLBACK")
            raise MigrationError(
                f"migration {migration.version} ({migration.name}) failed and was rolled back: "
                f"{error}"
            ) from error

    @contextmanager
    def transaction(self) -> Iterator[None]:
        """Run a block atomically: commit on success, roll back on any exception."""
        self.conn.execute("BEGIN TRANSACTION")
        try:
            yield
        except BaseException:
            self.conn.execute("ROLLBACK")
            raise
        self.conn.execute("COMMIT")

    # -- introspection -----------------------------------------------------------------

    def table_names(self, *, include_views: bool = False) -> list[str]:
        kinds = "('BASE TABLE', 'VIEW')" if include_views else "('BASE TABLE')"
        rows = self.conn.execute(
            "SELECT table_name FROM information_schema.tables "
            f"WHERE table_schema = 'main' AND table_type IN {kinds} ORDER BY table_name"
        ).fetchall()
        return [str(row[0]) for row in rows]

    def columns(self, table: str) -> list[tuple[str, str, bool]]:
        """Return ``(column_name, data_type, is_nullable)`` for ``table`` in ordinal order."""
        rows = self.conn.execute(
            "SELECT column_name, data_type, is_nullable FROM information_schema.columns "
            "WHERE table_schema = 'main' AND table_name = ? ORDER BY ordinal_position",
            [table],
        ).fetchall()
        return [(str(row[0]), str(row[1]), str(row[2]).upper() == "YES") for row in rows]

    def count(self, table: str) -> int:
        if table not in self.table_names(include_views=True):
            raise ValueError(f"unknown table or view: {table!r}")
        row = self.conn.execute(f'SELECT count(*) FROM "{table}"').fetchone()
        return int(row[0]) if row is not None else 0

    def query_df(self, sql: str, params: Sequence[Any] | None = None) -> pl.DataFrame:
        """Run a query and return a Polars DataFrame (no pyarrow dependency required)."""
        cursor = self.conn.execute(sql, list(params) if params is not None else [])
        description = cursor.description or []
        names = [str(column[0]) for column in description]
        rows = cursor.fetchall()
        if not rows:
            return pl.DataFrame({name: [] for name in names})
        return pl.DataFrame(rows, schema=names, orient="row")

    # -- typed writes ------------------------------------------------------------------

    def get_or_create_company(
        self,
        name: str,
        *,
        sector: str = "other",
        stage: str = "pre_seed",
        legal_name: str | None = None,
        website: str | None = None,
        description: str | None = None,
        hq_country: str | None = None,
        founded_year: int | None = None,
        github_org: str | None = None,
        huggingface_org: str | None = None,
        sec_cik: str | None = None,
    ) -> int:
        """Return the id of the company called ``name``, creating it if it does not exist.

        Existing rows are deliberately never updated here: DuckDB executes some UPDATEs as
        delete + insert, which conflicts with foreign keys from child tables.
        """
        existing = self.conn.execute("SELECT id FROM companies WHERE name = ?", [name]).fetchone()
        if existing is not None:
            return int(existing[0])
        row = self.conn.execute(
            """
            INSERT INTO companies (
                name, sector, stage, legal_name, website, description, hq_country,
                founded_year, github_org, huggingface_org, sec_cik
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            RETURNING id
            """,
            [
                name,
                sector,
                stage,
                legal_name,
                website,
                description,
                hq_country,
                founded_year,
                github_org,
                huggingface_org,
                sec_cik,
            ],
        ).fetchone()
        if row is None:
            raise RuntimeError("INSERT ... RETURNING produced no row")
        return int(row[0])

    def insert_founder(
        self,
        company_id: int,
        full_name: str,
        *,
        role: str = "founder",
        is_technical: bool = False,
        github_handle: str | None = None,
        linkedin_url: str | None = None,
        scholar_id: str | None = None,
        prior_orgs: Sequence[str] | None = None,
        equity_pct: Decimal | None = None,
    ) -> int:
        row = self.conn.execute(
            """
            INSERT INTO founders (
                company_id, full_name, role, is_technical, github_handle, linkedin_url,
                scholar_id, prior_orgs, equity_pct
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            RETURNING id
            """,
            [
                company_id,
                full_name,
                role,
                is_technical,
                github_handle,
                linkedin_url,
                scholar_id,
                _json_or_none(list(prior_orgs) if prior_orgs is not None else None),
                equity_pct,
            ],
        ).fetchone()
        if row is None:
            raise RuntimeError("INSERT ... RETURNING produced no row")
        return int(row[0])

    def insert_signal(
        self,
        company_id: int,
        *,
        signal_type: str,
        source: str,
        value: float,
        unit: str,
        observed_at: datetime,
        source_ref: str = "",
        window_days: int | None = None,
        payload: Mapping[str, Any] | None = None,
    ) -> int:
        row = self.conn.execute(
            """
            INSERT INTO signals (
                company_id, signal_type, source, source_ref, value, unit, window_days,
                observed_at, payload
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            RETURNING id
            """,
            [
                company_id,
                signal_type,
                source,
                source_ref,
                value,
                unit,
                window_days,
                observed_at,
                _json_or_none(dict(payload) if payload is not None else None),
            ],
        ).fetchone()
        if row is None:
            raise RuntimeError("INSERT ... RETURNING produced no row")
        return int(row[0])

    def insert_deal(
        self,
        company_id: int,
        *,
        deal_type: str,
        round_label: str,
        amount_usd: Decimal,
        status: str = "modeled",
        investor_name: str | None = None,
        valuation_cap_usd: Decimal | None = None,
        discount_rate: Decimal | None = None,
        pro_rata_right: bool = False,
        pre_money_usd: Decimal | None = None,
        post_money_usd: Decimal | None = None,
        price_per_share: Decimal | None = None,
        liquidation_multiple: Decimal | None = None,
        participation: str | None = None,
        option_pool_target_pct: Decimal | None = None,
        closed_on: date | None = None,
        terms: Mapping[str, Any] | None = None,
    ) -> int:
        row = self.conn.execute(
            """
            INSERT INTO deals (
                company_id, deal_type, round_label, status, investor_name, amount_usd,
                valuation_cap_usd, discount_rate, pro_rata_right, pre_money_usd, post_money_usd,
                price_per_share, liquidation_multiple, participation, option_pool_target_pct,
                closed_on, terms
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            RETURNING id
            """,
            [
                company_id,
                deal_type,
                round_label,
                status,
                investor_name,
                amount_usd,
                valuation_cap_usd,
                discount_rate,
                pro_rata_right,
                pre_money_usd,
                post_money_usd,
                price_per_share,
                liquidation_multiple,
                participation,
                option_pool_target_pct,
                closed_on,
                _json_or_none(dict(terms) if terms is not None else None),
            ],
        ).fetchone()
        if row is None:
            raise RuntimeError("INSERT ... RETURNING produced no row")
        return int(row[0])

    def insert_ic_memo(
        self,
        company_id: int,
        *,
        title: str,
        recommendation: str,
        thesis_md: str,
        deal_id: int | None = None,
        conviction_score: Decimal | None = None,
        bull_case_md: str | None = None,
        bear_case_md: str | None = None,
        moat_scores: Mapping[str, Any] | None = None,
        risks: Sequence[str] | None = None,
        author: str = "alphagraph",
        model_name: str | None = None,
    ) -> int:
        """Insert a memo; the version auto-increments per company."""
        row = self.conn.execute(
            """
            INSERT INTO ic_memos (
                company_id, deal_id, version, title, recommendation, conviction_score,
                thesis_md, bull_case_md, bear_case_md, moat_scores, risks, author, model_name
            ) VALUES (
                ?, ?,
                (SELECT coalesce(max(version), 0) + 1 FROM ic_memos WHERE company_id = ?),
                ?, ?, ?, ?, ?, ?, ?, ?, ?, ?
            )
            RETURNING id
            """,
            [
                company_id,
                deal_id,
                company_id,
                title,
                recommendation,
                conviction_score,
                thesis_md,
                bull_case_md,
                bear_case_md,
                _json_or_none(dict(moat_scores) if moat_scores is not None else None),
                _json_or_none(list(risks) if risks is not None else None),
                author,
                model_name,
            ],
        ).fetchone()
        if row is None:
            raise RuntimeError("INSERT ... RETURNING produced no row")
        return int(row[0])
