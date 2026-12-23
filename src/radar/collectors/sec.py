"""SEC EDGAR collector: Form D (Regulation D private placement) filings.

A company that raises money privately in the US usually files a Form D within 15 days of the
first sale. The filing reveals the offering size, the amount sold so far, the date of first sale
and the number of investors, which makes it a strong, public, dated funding signal.

Discovery uses ``https://data.sec.gov/submissions/CIK##########.json`` (recent filings, with form
type, accession number and filing date). Each ``D`` or ``D/A`` filing's ``primary_doc.xml`` is then
read from the EDGAR archive. A descriptive ``User-Agent`` with contact details is mandatory for
SEC access and is supplied by the client; request spacing is enforced by the client's per-host
rate limiter. The company's CIK must be configured: there is no reliable name search for private
issuers.

The XML parser looks fields up by tag name anywhere in the document and ignores namespaces, so it
tolerates schema-version differences. Non-numeric amounts (for example "Indefinite") become
``None`` instead of raising.
"""

import re
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any

from src.radar.http import NotFoundError, ThrottledClient
from src.radar.models import (
    CollectorError,
    CollectorOutput,
    CompanyTarget,
    RawSignal,
    parse_timestamp,
)
from src.radar.xmlutil import find_child_text, find_text, local_name, parse_xml

SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK{cik}.json"
FILING_URL = "https://www.sec.gov/Archives/edgar/data/{cik}/{accession}/primary_doc.xml"
FORM_D_TYPES = frozenset({"D", "D/A"})


@dataclass(frozen=True, slots=True)
class FormD:
    issuer: str | None
    is_amendment: bool
    first_sale: str | None
    offering_amount: float | None
    amount_sold: float | None
    amount_remaining: float | None
    investors: int | None
    industry: str | None
    related_persons: int


def _amount(text: str | None) -> float | None:
    if text is None:
        return None
    try:
        value = float(text.replace(",", "").replace("$", ""))
    except ValueError:
        return None
    return value if value >= 0 else None


def parse_form_d(text: str) -> FormD:
    """Parse a Form D ``primary_doc.xml``."""
    root = parse_xml(text)
    investors_text = find_text(root, "totalNumberAlreadyInvested")
    amendment = find_text(root, "isAmendment") or ""
    submission_type = find_text(root, "submissionType") or ""
    return FormD(
        issuer=find_child_text(root, "primaryIssuer", "entityName")
        or find_text(root, "entityName"),
        is_amendment=amendment.lower() == "true" or submission_type.upper() == "D/A",
        first_sale=find_child_text(root, "dateOfFirstSale", "value"),
        offering_amount=_amount(find_text(root, "totalOfferingAmount")),
        amount_sold=_amount(find_text(root, "totalAmountSold")),
        amount_remaining=_amount(find_text(root, "totalRemaining")),
        investors=int(investors_text) if investors_text and investors_text.isdigit() else None,
        industry=find_text(root, "industryGroupType"),
        related_persons=sum(1 for el in root.iter() if local_name(el.tag) == "relatedPersonInfo"),
    )


def normalise_cik(raw: str) -> tuple[str, str]:
    """Return ``(10-digit zero-padded CIK, CIK without leading zeros)``."""
    digits = re.sub(r"\D", "", raw)
    if not digits or len(digits) > 10 or int(digits) == 0:
        raise CollectorError(f"invalid SEC CIK {raw!r}")
    return f"{int(digits):010d}", str(int(digits))


class SecFormDCollector:
    name = "sec_edgar"

    def __init__(self, *, max_filings: int = 10, lookback_days: int = 3 * 365) -> None:
        if max_filings < 1 or lookback_days < 1:
            raise ValueError("max_filings and lookback_days must be >= 1")
        self._max_filings = max_filings
        self._lookback_days = lookback_days

    def applies_to(self, target: CompanyTarget) -> bool:
        return bool(target.sec_cik)

    async def collect(
        self, target: CompanyTarget, client: ThrottledClient, now: datetime
    ) -> CollectorOutput:
        if not target.sec_cik:
            raise CollectorError("no SEC CIK configured")
        padded, plain = normalise_cik(target.sec_cik)
        try:
            submissions = await client.get_json(SUBMISSIONS_URL.format(cik=padded))
        except NotFoundError as error:
            raise CollectorError(f"SEC has no submissions for CIK {padded}") from error

        filings = self._recent_form_d(submissions, now)
        warnings: list[str] = []
        signals: list[RawSignal] = []
        for accession, filed in filings:
            url = FILING_URL.format(cik=plain, accession=accession.replace("-", ""))
            try:
                form = parse_form_d(await client.get_text(url))
            except NotFoundError:
                warnings.append(f"filing {accession}: primary_doc.xml not found")
                continue
            except CollectorError as error:
                warnings.append(f"filing {accession}: {error}")
                continue
            amount = form.amount_sold if form.amount_sold is not None else form.offering_amount
            if amount is None:
                warnings.append(f"filing {accession}: no numeric offering amount")
                continue
            signals.append(
                RawSignal(
                    signal_type="sec_form_d",
                    source="sec_edgar",
                    value=amount,
                    unit="usd",
                    observed_at=filed,
                    source_ref=accession,
                    payload={
                        "accession_number": accession,
                        "cik": padded,
                        "issuer": form.issuer,
                        "is_amendment": form.is_amendment,
                        "date_of_first_sale": form.first_sale,
                        "total_offering_amount": form.offering_amount,
                        "total_amount_sold": form.amount_sold,
                        "total_remaining": form.amount_remaining,
                        "investors": form.investors,
                        "industry": form.industry,
                        "related_persons": form.related_persons,
                    },
                )
            )
        if not filings:
            warnings.append(f"no Form D filings in the last {self._lookback_days} days")
        return CollectorOutput(signals=tuple(signals), warnings=tuple(warnings))

    def _recent_form_d(self, submissions: Any, now: datetime) -> list[tuple[str, datetime]]:
        """``(accession number, filing date)`` of the newest Form D filings inside the lookback."""
        try:
            recent = submissions["filings"]["recent"]
            forms = recent["form"]
            accessions = recent["accessionNumber"]
            dates = recent["filingDate"]
        except (KeyError, TypeError) as error:
            raise CollectorError("unexpected SEC submissions document") from error
        cutoff = now - timedelta(days=self._lookback_days)
        found: list[tuple[str, datetime]] = []
        for form, accession, date in zip(forms, accessions, dates, strict=False):
            if form not in FORM_D_TYPES:
                continue
            try:
                filed = parse_timestamp(str(date))
            except ValueError:
                continue
            if filed >= cutoff:
                found.append((str(accession), filed))
        found.sort(key=lambda item: item[1], reverse=True)
        return found[: self._max_filings]
