"""GitHub collector: stars and star velocity per repository.

Stars come from ``GET /repos/{owner}/{repo}`` (or from the org/user repository listing).
Velocity is measured over a window (default 7 days) by reading the stargazers list with the
``application/vnd.github.star+json`` media type, which adds ``starred_at`` timestamps. Stargazers
are normally returned oldest first, so the newest stars are on the last page; the collector starts
there and walks backwards until it crosses the window boundary, capped at ``max_pages`` requests
per repository (a capped result is flagged ``truncated`` and is a lower bound). The ordering is
detected from the first page read, so a newest-first listing is handled too.
"""

import math
from datetime import datetime, timedelta
from typing import Any

from src.radar.http import (
    HttpError,
    HttpStatusError,
    NotFoundError,
    RateLimitedError,
    ThrottledClient,
)
from src.radar.models import (
    CollectorError,
    CollectorOutput,
    CompanyTarget,
    RawSignal,
    parse_timestamp,
)

API = "https://api.github.com"
STAR_MEDIA_TYPE = "application/vnd.github.star+json"


def _stars(repo: dict[str, Any]) -> int:
    value = repo.get("stargazers_count")
    if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
        return value
    return 0


class GitHubCollector:
    name = "github"

    def __init__(
        self,
        *,
        max_repos: int = 5,
        window_days: int = 7,
        per_page: int = 100,
        max_pages: int = 10,
        velocity: bool = True,
    ) -> None:
        if max_repos < 1 or window_days < 1 or max_pages < 1:
            raise ValueError("max_repos, window_days and max_pages must be >= 1")
        if not 1 <= per_page <= 100:
            raise ValueError("per_page must be between 1 and 100")
        self._max_repos = max_repos
        self._window_days = window_days
        self._per_page = per_page
        self._max_pages = max_pages
        self._velocity = velocity

    def applies_to(self, target: CompanyTarget) -> bool:
        return bool(target.github_org) or bool(target.github_repos)

    async def collect(
        self, target: CompanyTarget, client: ThrottledClient, now: datetime
    ) -> CollectorOutput:
        warnings: list[str] = []
        repos: list[tuple[str, int]] = []

        if target.github_repos:
            for full_name in target.github_repos:
                try:
                    data = await client.get_json(f"{API}/repos/{full_name}")
                except NotFoundError:
                    warnings.append(f"repository {full_name} was not found")
                    continue
                if not isinstance(data, dict):
                    raise CollectorError(f"unexpected response for repository {full_name}")
                repos.append((str(data.get("full_name", full_name)), _stars(data)))
        elif target.github_org:
            repos = await self._org_repos(client, target.github_org)

        if not repos:
            raise CollectorError("no GitHub repositories could be read for this company")

        signals: list[RawSignal] = []
        velocity_enabled = self._velocity
        if not velocity_enabled:
            warnings.append(
                "star velocity not collected: GitHub requires authentication for the "
                "stargazers endpoint (set GITHUB_TOKEN)"
            )
        for full_name, stars in repos:
            signals.append(
                RawSignal(
                    signal_type="github_stars",
                    source="github",
                    value=float(stars),
                    unit="stars",
                    observed_at=now,
                    source_ref=full_name,
                    payload={"repo": full_name},
                )
            )
            if not velocity_enabled:
                continue
            try:
                gained, pages, truncated = await self._stars_in_window(
                    client, full_name, stars, now
                )
            except NotFoundError:
                warnings.append(f"stargazers for {full_name} were not found")
                continue
            except HttpError as error:
                # The stars are already safe; losing velocity must not lose them.
                warnings.append(f"{full_name}: star velocity unavailable ({error})")
                if isinstance(error, RateLimitedError) or (
                    isinstance(error, HttpStatusError) and error.status_code in (401, 403)
                ):
                    velocity_enabled = False  # it would fail for every remaining repository too
                continue
            signals.append(
                RawSignal(
                    signal_type="github_stars_velocity",
                    source="github",
                    value=gained * 7 / self._window_days,
                    unit="stars/week",
                    observed_at=now,
                    source_ref=full_name,
                    window_days=self._window_days,
                    payload={
                        "repo": full_name,
                        "stars_in_window": gained,
                        "pages_fetched": pages,
                        "truncated": truncated,
                    },
                )
            )
            if truncated:
                warnings.append(
                    f"{full_name}: star velocity is a lower bound (stopped after {pages} pages)"
                )
        return CollectorOutput(signals=tuple(signals), warnings=tuple(warnings))

    async def _org_repos(self, client: ThrottledClient, account: str) -> list[tuple[str, int]]:
        """Top public, non-fork, non-archived repositories of an organisation or user."""
        try:
            data = await client.get_json(
                f"{API}/orgs/{account}/repos",
                params={"per_page": 100, "type": "public", "sort": "pushed"},
            )
        except NotFoundError:
            try:
                data = await client.get_json(
                    f"{API}/users/{account}/repos",
                    params={"per_page": 100, "type": "owner", "sort": "pushed"},
                )
            except NotFoundError as error:
                raise CollectorError(f"GitHub account {account!r} was not found") from error
        if not isinstance(data, list):
            raise CollectorError(f"unexpected repository listing for {account!r}")
        candidates = [
            repo
            for repo in data
            if isinstance(repo, dict)
            and not repo.get("fork")
            and not repo.get("archived")
            and repo.get("full_name")
        ]
        candidates.sort(key=lambda repo: (-_stars(repo), str(repo["full_name"])))
        return [(str(repo["full_name"]), _stars(repo)) for repo in candidates[: self._max_repos]]

    async def _stars_in_window(
        self, client: ThrottledClient, full_name: str, total_stars: int, now: datetime
    ) -> tuple[int, int, bool]:
        """Return ``(stars gained in the window, pages fetched, truncated)``.

        Stargazers are normally listed oldest first, so the newest stars are on the last page and
        the walk goes backwards. The ordering is not guaranteed by the documentation, so it is
        detected from the first page read: if that page is newest-first, the walk restarts at
        page 1 and goes forwards. Either way the walk visits stars from newest to oldest and
        stops at the first page that crosses the window boundary.
        """
        if total_stars <= 0:
            return 0, 0, False
        cutoff = now - timedelta(days=self._window_days)
        last_page = math.ceil(total_stars / self._per_page)
        page, step = last_page, -1
        gained = 0
        pages = 0
        order_known = False
        while 1 <= page <= last_page:
            if pages >= self._max_pages:
                return gained, pages, True
            items = await client.get_json(
                f"{API}/repos/{full_name}/stargazers",
                params={"per_page": self._per_page, "page": page},
                headers={"Accept": STAR_MEDIA_TYPE},
            )
            pages += 1
            if not isinstance(items, list):
                raise CollectorError(f"unexpected stargazers response for {full_name}")
            starred = [
                parse_timestamp(str(item["starred_at"]))
                for item in items
                if isinstance(item, dict) and item.get("starred_at")
            ]
            if not order_known and len(starred) > 1:
                order_known = True
                if starred[0] > starred[-1] and step == -1:  # newest first: walk forwards instead
                    page, step = 1, 1
                    continue
            gained += sum(1 for moment in starred if moment >= cutoff)
            if starred and min(starred) < cutoff:
                break
            page += step
        return gained, pages, False
