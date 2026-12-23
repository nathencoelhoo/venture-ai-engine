"""Entity resolution: score possible matches between a company and external identifiers.

A wrong merge poisons every downstream score, so nothing here links identifiers automatically.
Candidates above a minimum score are *queued* (``entity_candidates``) for a human to confirm.
The scoring is deterministic and explainable: each score comes with the reasons behind it.
"""

import re
from dataclasses import dataclass
from difflib import SequenceMatcher
from typing import Any
from urllib.parse import quote, urlsplit

from src.radar.http import NotFoundError, ThrottledClient

GITHUB_API = "https://api.github.com"
NAME_WEIGHT = 0.6
DOMAIN_WEIGHT = 0.4

_STOPWORDS = frozenset(
    {
        "inc", "incorporated", "llc", "ltd", "limited", "corp", "corporation", "co", "company",
        "labs", "lab", "technologies", "technology", "tech", "ai", "the", "hq", "gmbh", "plc",
    }
)  # fmt: skip


@dataclass(frozen=True, slots=True)
class MatchScore:
    score: float
    reasons: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class DiscoveredCandidate:
    source: str
    external_id: str
    score: float
    reasons: tuple[str, ...]


def normalize_name(name: str) -> str:
    """Lowercase and drop punctuation and corporate suffixes (``Acme Labs, Inc.`` -> ``acme``)."""
    tokens = re.findall(r"[a-z0-9]+", name.lower())
    kept = [token for token in tokens if token not in _STOPWORDS]
    return "".join(kept or tokens)


def name_similarity(first: str, second: str) -> float:
    """Similarity in ``[0, 1]`` between two organisation names."""
    a, b = normalize_name(first), normalize_name(second)
    if not a or not b:
        return 0.0
    if a == b:
        return 1.0
    ratio = SequenceMatcher(None, a, b).ratio()
    contained = (a in b or b in a) and min(len(a), len(b)) >= 4
    return max(ratio, 0.9 if contained else 0.0)


def host_of(url: str | None) -> str | None:
    """Lowercase host without a leading ``www.``; accepts bare domains like ``acme.ai``."""
    if not url or not url.strip():
        return None
    text = url.strip()
    if "//" not in text:
        text = f"//{text}"
    host = (urlsplit(text).hostname or "").lower()
    host = host.removeprefix("www.")
    return host or None


def domains_match(first: str | None, second: str | None) -> bool:
    a, b = host_of(first), host_of(second)
    if not a or not b:
        return False
    return a == b or a.endswith(f".{b}") or b.endswith(f".{a}")


def score_org_match(
    company_name: str,
    company_website: str | None,
    *,
    login: str,
    display_name: str | None,
    blog: str | None,
) -> MatchScore:
    """Score how likely a GitHub organisation is the company (name 60%, website 40%)."""
    name_score = max(
        name_similarity(company_name, login),
        name_similarity(company_name, display_name or ""),
    )
    domain_hit = domains_match(company_website, blog)
    reasons = [f"name similarity {name_score:.2f} ({login})"]
    if domain_hit:
        reasons.append(f"website matches organisation blog ({host_of(blog)})")
    score = NAME_WEIGHT * name_score + (DOMAIN_WEIGHT if domain_hit else 0.0)
    return MatchScore(score=round(score, 4), reasons=tuple(reasons))


async def discover_github_orgs(
    client: ThrottledClient,
    company_name: str,
    company_website: str | None,
    *,
    limit: int = 5,
    min_score: float = 0.5,
) -> list[DiscoveredCandidate]:
    """Search GitHub organisations by company name and score the top hits."""
    data: Any = await client.get_json(
        f"{GITHUB_API}/search/users",
        params={"q": f"{quote(company_name)} type:org", "per_page": limit},
    )
    items = data.get("items", []) if isinstance(data, dict) else []
    found: list[DiscoveredCandidate] = []
    for item in items[:limit]:
        login = item.get("login") if isinstance(item, dict) else None
        if not isinstance(login, str) or not login:
            continue
        try:
            org = await client.get_json(f"{GITHUB_API}/orgs/{login}")
        except NotFoundError:
            continue
        if not isinstance(org, dict):
            continue
        match = score_org_match(
            company_name,
            company_website,
            login=login,
            display_name=org.get("name") if isinstance(org.get("name"), str) else None,
            blog=org.get("blog") if isinstance(org.get("blog"), str) else None,
        )
        if match.score >= min_score:
            found.append(DiscoveredCandidate("github_org", login, match.score, match.reasons))
    found.sort(key=lambda candidate: (-candidate.score, candidate.external_id))
    return found
