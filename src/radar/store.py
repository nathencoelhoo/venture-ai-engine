"""Persistence for the radar: targets, idempotent signal inserts, the run log and candidates."""

import json
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal
from typing import Any

from src.core.database import CANDIDATE_SOURCES, RADAR_TARGET_TYPES, Database
from src.radar.models import CompanyTarget, RawSignal

_INSERT_SIGNAL = """
INSERT INTO signals (
    company_id, signal_type, source, source_ref, value, unit, window_days, observed_at, payload
) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
ON CONFLICT DO NOTHING
RETURNING id
"""

_CANDIDATE_TARGET_TYPE = {
    "github_org": "github_org",
    "huggingface_org": "huggingface_org",
    "sec_cik": "sec_cik",
}


@dataclass(frozen=True, slots=True)
class InsertCounts:
    inserted: int
    duplicates: int


@dataclass(frozen=True, slots=True)
class Candidate:
    id: int
    company: str
    source: str
    external_id: str
    score: Decimal
    reasons: list[str]
    status: str


def find_company_id(db: Database, name: str) -> int | None:
    row = db.conn.execute("SELECT id FROM companies WHERE name = ?", [name]).fetchone()
    return int(row[0]) if row is not None else None


def require_company_id(db: Database, name: str) -> int:
    company_id = find_company_id(db, name)
    if company_id is None:
        raise ValueError(f"unknown company {name!r}; add it with 'venture-ai company add'")
    return company_id


# -- targets ---------------------------------------------------------------------------------


def add_target(db: Database, company_id: int, target_type: str, value: str) -> bool:
    """Register a radar target; return ``False`` if it was already registered."""
    if target_type not in RADAR_TARGET_TYPES:
        raise ValueError(f"unknown target type {target_type!r}")
    rows = db.conn.execute(
        "INSERT INTO radar_targets (company_id, target_type, value) VALUES (?, ?, ?) "
        "ON CONFLICT DO NOTHING RETURNING id",
        [company_id, target_type, value.strip()],
    ).fetchall()
    return len(rows) == 1


def load_targets(db: Database, names: Sequence[str] | None = None) -> list[CompanyTarget]:
    """Build collector targets from the ``companies`` columns plus ``radar_targets`` rows."""
    if names:
        unknown = [name for name in names if find_company_id(db, name) is None]
        if unknown:
            raise ValueError(f"unknown company: {', '.join(unknown)}")
    sql = (
        "SELECT c.id, c.name, c.github_org, c.huggingface_org, c.sec_cik, t.target_type, t.value "
        "FROM companies AS c LEFT JOIN radar_targets AS t ON t.company_id = c.id "
    )
    params: list[Any] = []
    if names:
        sql += f"WHERE c.name IN ({', '.join('?' for _ in names)}) "
        params.extend(names)
    sql += "ORDER BY c.id, t.id"

    order: list[int] = []
    base: dict[int, dict[str, Any]] = {}
    for row in db.conn.execute(sql, params).fetchall():
        company_id = int(row[0])
        if company_id not in base:
            order.append(company_id)
            base[company_id] = {
                "name": str(row[1]),
                "github_org": row[2],
                "huggingface_org": row[3],
                "sec_cik": row[4],
                "github_repo": [],
                "arxiv_query": [],
                "extra": {},
            }
        if row[5] is None:
            continue
        kind, value = str(row[5]), str(row[6])
        entry = base[company_id]
        if kind in ("github_repo", "arxiv_query"):
            entry[kind].append(value)
        else:
            entry["extra"].setdefault(kind, value)

    targets: list[CompanyTarget] = []
    for company_id in order:
        entry = base[company_id]
        extra: dict[str, str] = entry["extra"]
        targets.append(
            CompanyTarget(
                company_id=company_id,
                name=entry["name"],
                github_org=entry["github_org"] or extra.get("github_org"),
                github_repos=tuple(entry["github_repo"]),
                huggingface_org=entry["huggingface_org"] or extra.get("huggingface_org"),
                sec_cik=entry["sec_cik"] or extra.get("sec_cik"),
                arxiv_queries=tuple(entry["arxiv_query"]),
            )
        )
    return targets


# -- signals and runs ------------------------------------------------------------------------


def insert_signals(db: Database, company_id: int, signals: Sequence[RawSignal]) -> InsertCounts:
    """Insert signals atomically. Rows that already exist (same unique key) are skipped."""
    inserted = 0
    with db.transaction():
        for signal in signals:
            payload = (
                json.dumps(dict(signal.payload), sort_keys=True, default=str)
                if signal.payload is not None
                else None
            )
            rows = db.conn.execute(
                _INSERT_SIGNAL,
                [
                    company_id,
                    signal.signal_type,
                    signal.source,
                    signal.source_ref,
                    signal.value,
                    signal.unit,
                    signal.window_days,
                    signal.observed_at,
                    payload,
                ],
            ).fetchall()
            inserted += len(rows)
    return InsertCounts(inserted=inserted, duplicates=len(signals) - inserted)


def record_run(
    db: Database,
    company_id: int,
    collector: str,
    status: str,
    started_at: datetime,
    finished_at: datetime,
    counts: InsertCounts,
    detail: str | None,
) -> int:
    row = db.conn.execute(
        "INSERT INTO collector_runs (company_id, collector, status, started_at, finished_at, "
        "signals_inserted, signals_duplicate, detail) VALUES (?, ?, ?, ?, ?, ?, ?, ?) "
        "RETURNING id",
        [
            company_id,
            collector,
            status,
            started_at,
            finished_at,
            counts.inserted,
            counts.duplicates,
            detail,
        ],
    ).fetchone()
    if row is None:
        raise RuntimeError("INSERT ... RETURNING produced no row")
    return int(row[0])


# -- entity candidates -----------------------------------------------------------------------


def propose_candidate(
    db: Database,
    company_id: int,
    source: str,
    external_id: str,
    score: float,
    reasons: Sequence[str],
) -> bool:
    """Queue a possible identifier match for human review; ``False`` if already queued."""
    if source not in CANDIDATE_SOURCES:
        raise ValueError(f"unknown candidate source {source!r}")
    rows = db.conn.execute(
        "INSERT INTO entity_candidates (company_id, source, external_id, score, reasons) "
        "VALUES (?, ?, ?, ?, ?) ON CONFLICT DO NOTHING RETURNING id",
        [company_id, source, external_id, round(score, 4), json.dumps(list(reasons))],
    ).fetchall()
    return len(rows) == 1


def list_candidates(db: Database, status: str | None = "pending") -> list[Candidate]:
    sql = (
        "SELECT e.id, c.name, e.source, e.external_id, e.score, e.reasons, e.status "
        "FROM entity_candidates AS e JOIN companies AS c ON c.id = e.company_id "
    )
    params: list[Any] = []
    if status is not None:
        sql += "WHERE e.status = ? "
        params.append(status)
    sql += "ORDER BY e.score DESC, e.id"
    candidates: list[Candidate] = []
    for row in db.conn.execute(sql, params).fetchall():
        reasons = json.loads(row[5]) if row[5] else []
        candidates.append(
            Candidate(
                id=int(row[0]),
                company=str(row[1]),
                source=str(row[2]),
                external_id=str(row[3]),
                score=Decimal(str(row[4])),
                reasons=[str(reason) for reason in reasons],
                status=str(row[6]),
            )
        )
    return candidates


def resolve_candidate(db: Database, candidate_id: int, *, accept: bool) -> Candidate:
    """Confirm or reject a pending candidate. Confirming registers it as a radar target."""
    row = db.conn.execute(
        "SELECT company_id, source, external_id, status FROM entity_candidates WHERE id = ?",
        [candidate_id],
    ).fetchone()
    if row is None:
        raise ValueError(f"no candidate with id {candidate_id}")
    company_id, source, external_id, status = int(row[0]), str(row[1]), str(row[2]), str(row[3])
    if status != "pending":
        raise ValueError(f"candidate {candidate_id} is already {status}")
    with db.transaction():
        db.conn.execute(
            "UPDATE entity_candidates SET status = ?, resolved_at = current_timestamp WHERE id = ?",
            ["confirmed" if accept else "rejected", candidate_id],
        )
        if accept:
            add_target(db, company_id, _CANDIDATE_TARGET_TYPE[source], external_id)
    return next(item for item in list_candidates(db, status=None) if item.id == candidate_id)
