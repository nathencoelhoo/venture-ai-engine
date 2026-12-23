"""arXiv collector: research output and (via OpenAlex) citations.

Each configured ``arxiv_query`` is a full arXiv ``search_query`` (for example
``au:"Doe_J" AND cat:cs.LG`` or ``all:"Acme AI"``). The collector fetches the newest papers
matching the query, counts those submitted inside the window, and then looks up citation counts
for the recent papers on OpenAlex. Citations are stored with ``source = 'arxiv'`` and
``payload.provider = 'openalex'`` (the schema's ``source`` check has no separate OpenAlex value).

Overlapping queries for one company will double count shared papers; keep queries disjoint.
"""

import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from datetime import datetime, timedelta

from src.radar.collectors.openalex import cited_by_count
from src.radar.http import ThrottledClient
from src.radar.models import (
    CollectorError,
    CollectorOutput,
    CompanyTarget,
    RawSignal,
    parse_timestamp,
)
from src.radar.xmlutil import local_name, parse_xml

API = "https://export.arxiv.org/api/query"
_VERSION_SUFFIX = re.compile(r"v\d+$")


@dataclass(frozen=True, slots=True)
class ArxivEntry:
    arxiv_id: str
    title: str
    published: datetime


def parse_atom(text: str) -> tuple[int, list[ArxivEntry]]:
    """Parse an arXiv Atom feed into ``(total results, entries)``."""
    root = parse_xml(text)
    total = 0
    entries: list[ArxivEntry] = []
    for element in root:
        name = local_name(element.tag)
        if name == "totalResults" and element.text and element.text.strip().isdigit():
            total = int(element.text.strip())
        elif name == "entry":
            entry = _parse_entry(element)
            if entry is not None:
                entries.append(entry)
    return total, entries


def _parse_entry(element: ET.Element) -> ArxivEntry | None:
    fields: dict[str, str] = {}
    for child in element:
        fields.setdefault(local_name(child.tag), (child.text or "").strip())
    raw_id = fields.get("id", "")
    published = fields.get("published", "")
    if "/abs/" not in raw_id or not published:
        return None  # arXiv returns a single error "entry" without /abs/ for bad queries
    arxiv_id = _VERSION_SUFFIX.sub("", raw_id.split("/abs/", 1)[1])
    try:
        moment = parse_timestamp(published)
    except ValueError:
        return None
    title = " ".join(fields.get("title", "").split())
    return ArxivEntry(arxiv_id=arxiv_id, title=title, published=moment)


class ArxivCollector:
    name = "arxiv"

    def __init__(
        self,
        *,
        window_days: int = 365,
        max_results: int = 100,
        citations: bool = True,
        max_citation_lookups: int = 20,
        openalex_mailto: str | None = None,
        openalex_api_key: str | None = None,
    ) -> None:
        if window_days < 1 or not 1 <= max_results <= 2000 or max_citation_lookups < 0:
            raise ValueError("invalid arXiv collector limits")
        self._window_days = window_days
        self._max_results = max_results
        self._citations = citations
        self._max_lookups = max_citation_lookups
        self._mailto = openalex_mailto
        self._api_key = openalex_api_key

    def applies_to(self, target: CompanyTarget) -> bool:
        return bool(target.arxiv_queries)

    async def collect(
        self, target: CompanyTarget, client: ThrottledClient, now: datetime
    ) -> CollectorOutput:
        signals: list[RawSignal] = []
        warnings: list[str] = []
        cutoff = now - timedelta(days=self._window_days)

        for query in target.arxiv_queries:
            text = await client.get_text(
                API,
                params={
                    "search_query": query,
                    "sortBy": "submittedDate",
                    "sortOrder": "descending",
                    "start": 0,
                    "max_results": self._max_results,
                },
            )
            total, entries = parse_atom(text)
            recent = [entry for entry in entries if entry.published >= cutoff]
            truncated = len(entries) >= self._max_results and len(recent) == len(entries)
            if truncated:
                warnings.append(f"query {query!r}: paper count is a lower bound (result cap hit)")
            signals.append(
                RawSignal(
                    signal_type="arxiv_papers",
                    source="arxiv",
                    value=float(len(recent)),
                    unit=f"papers/{self._window_days}d",
                    observed_at=now,
                    source_ref=query,
                    window_days=self._window_days,
                    payload={
                        "query": query,
                        "total_results": total,
                        "truncated": truncated,
                        "latest": [
                            {
                                "id": entry.arxiv_id,
                                "title": entry.title,
                                "published": entry.published.isoformat(),
                            }
                            for entry in recent[:5]
                        ],
                    },
                )
            )
            if self._citations and recent and self._max_lookups:
                signals.append(await self._citation_signal(client, query, recent, now, warnings))
        if not signals:
            raise CollectorError("no arXiv queries produced data")
        return CollectorOutput(signals=tuple(signals), warnings=tuple(warnings))

    async def _citation_signal(
        self,
        client: ThrottledClient,
        query: str,
        recent: list[ArxivEntry],
        now: datetime,
        warnings: list[str],
    ) -> RawSignal:
        total = 0
        counted = 0
        missing = 0
        for entry in recent[: self._max_lookups]:
            count = await cited_by_count(
                client, entry.arxiv_id, mailto=self._mailto, api_key=self._api_key
            )
            if count is None:
                missing += 1
            else:
                total += count
                counted += 1
        if missing:
            warnings.append(f"query {query!r}: OpenAlex had no record for {missing} paper(s)")
        return RawSignal(
            signal_type="arxiv_citations",
            source="arxiv",
            value=float(total),
            unit="citations",
            observed_at=now,
            source_ref=query,
            payload={
                "provider": "openalex",
                "papers_counted": counted,
                "papers_without_record": missing,
                "lookups_capped": len(recent) > self._max_lookups,
            },
        )
