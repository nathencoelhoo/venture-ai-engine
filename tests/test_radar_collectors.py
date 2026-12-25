"""Tests for the GitHub, HuggingFace, arXiv/OpenAlex and SEC collectors (offline, fixtures)."""

import asyncio
import json
from collections.abc import Callable
from datetime import datetime, timedelta
from typing import Any

import httpx
import pytest

from radar_support import (
    FakeWeb,
    Handler,
    fixture_text,
    json_ok,
    make_client,
    status_only,
    text_ok,
)
from src.radar.collectors.arxiv import ArxivCollector, parse_atom
from src.radar.collectors.github import STAR_MEDIA_TYPE, GitHubCollector
from src.radar.collectors.huggingface import HuggingFaceCollector
from src.radar.collectors.sec import SecFormDCollector, normalise_cik, parse_form_d
from src.radar.models import (
    Collector,
    CollectorError,
    CollectorOutput,
    CompanyTarget,
    RawSignal,
)

NOW = datetime(2026, 6, 15, 12, 0, 0)


def target(**overrides: Any) -> CompanyTarget:
    params: dict[str, Any] = {"company_id": 1, "name": "Meridian Inference Labs"}
    params.update(overrides)
    return CompanyTarget(**params)


async def collect(collector: Collector, company: CompanyTarget, web: FakeWeb) -> CollectorOutput:
    async with make_client(web) as client:
        return await collector.collect(company, client, NOW)


def run(collector: Collector, company: CompanyTarget, web: FakeWeb) -> CollectorOutput:
    return asyncio.run(collect(collector, company, web))


def by_type(output: CollectorOutput, signal_type: str) -> list[RawSignal]:
    return [signal for signal in output.signals if signal.signal_type == signal_type]


def one(output: CollectorOutput, signal_type: str) -> RawSignal:
    (signal,) = by_type(output, signal_type)
    return signal


def iso(moment: datetime) -> str:
    return moment.strftime("%Y-%m-%dT%H:%M:%SZ")


# --------------------------------------------------------------------------------------
# GitHub
# --------------------------------------------------------------------------------------


def stargazer_pages(pages: dict[int, list[datetime]]) -> Handler:
    """Serve stargazer pages keyed by the ``page`` query parameter (oldest star first)."""

    def handler(request: httpx.Request) -> httpx.Response:
        page = int(request.url.params["page"])
        starred = pages.get(page, [])
        body = [{"starred_at": iso(moment), "user": {"login": f"user{i}"}}
                for i, moment in enumerate(starred)]
        return httpx.Response(200, json=body)

    return handler


def days_ago(days: float) -> datetime:
    return NOW - timedelta(days=days)


def repo_payload(full_name: str, stars: int) -> dict[str, Any]:
    return {"full_name": full_name, "stargazers_count": stars}


def test_github_reports_stars_and_velocity_from_the_newest_page() -> None:
    web = FakeWeb()
    web.route("api.github.com", "/repos/acme/engine", json_ok(repo_payload("acme/engine", 250)))
    older = [days_ago(30 - i * 0.1) for i in range(45)]  # all older than 7 days
    recent = [days_ago(5 - i) for i in range(5)]  # five stars inside the window
    pages = {3: older + recent}
    web.route("api.github.com", "/repos/acme/engine/stargazers", stargazer_pages(pages))

    output = run(GitHubCollector(), target(github_repos=("acme/engine",)), web)

    stars = one(output, "github_stars")
    assert (stars.value, stars.unit, stars.source_ref, stars.observed_at) == (
        250.0,
        "stars",
        "acme/engine",
        NOW,
    )
    velocity = one(output, "github_stars_velocity")
    assert velocity.value == 5.0
    assert velocity.unit == "stars/week"
    assert velocity.window_days == 7
    assert velocity.payload == {
        "repo": "acme/engine",
        "stars_in_window": 5,
        "pages_fetched": 1,
        "truncated": False,
    }
    (call,) = web.calls("api.github.com", "/repos/acme/engine/stargazers")
    assert call.url.params["page"] == "3"  # 250 stars / 100 per page -> the last page
    assert call.url.params["per_page"] == "100"
    assert call.headers["accept"] == STAR_MEDIA_TYPE
    assert output.warnings == ()


def test_github_walks_back_across_pages_until_the_window_boundary() -> None:
    web = FakeWeb()
    web.route("api.github.com", "/repos/acme/engine", json_ok(repo_payload("acme/engine", 250)))
    pages = {
        3: [days_ago(3 - i * 0.01) for i in range(50)],  # whole page inside the window
        2: [days_ago(40 - i * 0.1) for i in range(70)]
        + [days_ago(4 - i * 0.01) for i in range(30)],
    }
    web.route("api.github.com", "/repos/acme/engine/stargazers", stargazer_pages(pages))

    output = run(GitHubCollector(), target(github_repos=("acme/engine",)), web)

    velocity = one(output, "github_stars_velocity")
    assert velocity.value == 80.0
    assert velocity.payload is not None
    assert velocity.payload["pages_fetched"] == 2
    calls = web.calls("api.github.com", "/repos/acme/engine/stargazers")
    pages_requested = [call.url.params["page"] for call in calls]
    assert pages_requested == ["3", "2"]


def star_server(all_stars: list[datetime], *, newest_first: bool) -> Handler:
    """Serve a full stargazer history in either listing order, honouring page and per_page."""
    ordered = sorted(all_stars, reverse=newest_first)

    def handler(request: httpx.Request) -> httpx.Response:
        page = int(request.url.params["page"])
        size = int(request.url.params["per_page"])
        chunk = ordered[(page - 1) * size : page * size]
        return httpx.Response(200, json=[{"starred_at": iso(moment)} for moment in chunk])

    return handler


@pytest.mark.parametrize("newest_first", [False, True])
def test_github_velocity_is_correct_whichever_way_stargazers_are_ordered(
    newest_first: bool,
) -> None:
    history = [NOW - timedelta(days=(249 - i) * 0.05) for i in range(250)]
    truth = sum(1 for moment in history if moment >= NOW - timedelta(days=7))
    assert 100 < truth < 200  # the window spans more than one page

    web = FakeWeb()
    web.route("api.github.com", "/repos/acme/engine", json_ok(repo_payload("acme/engine", 250)))
    web.route(
        "api.github.com",
        "/repos/acme/engine/stargazers",
        star_server(history, newest_first=newest_first),
    )

    output = run(GitHubCollector(), target(github_repos=("acme/engine",)), web)

    velocity = one(output, "github_stars_velocity")
    assert velocity.value == float(truth)
    assert velocity.payload is not None
    assert velocity.payload["truncated"] is False
    calls = web.calls("api.github.com", "/repos/acme/engine/stargazers")
    pages = [call.url.params["page"] for call in calls]
    # oldest-first: start at the last page and walk back; newest-first: one probe, then page 1 up
    assert pages == (["3", "1", "2"] if newest_first else ["3", "2"])


def github_two_repos() -> FakeWeb:
    web = FakeWeb()
    for name in ("a", "b"):
        full = f"acme/{name}"
        web.route("api.github.com", f"/repos/{full}", json_ok(repo_payload(full, 50)))
    return web


def test_github_velocity_can_be_switched_off_and_says_why() -> None:
    web = github_two_repos()
    output = run(GitHubCollector(velocity=False), target(github_repos=("acme/a",)), web)
    assert [s.signal_type for s in output.signals] == ["github_stars"]
    assert web.calls("api.github.com", "/repos/acme/a/stargazers") == []
    assert any("GITHUB_TOKEN" in warning for warning in output.warnings)


def test_github_keeps_stars_when_the_stargazers_endpoint_requires_authentication() -> None:
    """Seen live: anonymous stargazer requests get 401 'Requires authentication'."""
    web = github_two_repos()
    unauthorised = json_ok({"message": "Requires authentication", "status": "401"}, status=401)
    web.route("api.github.com", "/repos/acme/a/stargazers", unauthorised)
    web.route("api.github.com", "/repos/acme/b/stargazers", unauthorised)

    output = run(GitHubCollector(), target(github_repos=("acme/a", "acme/b")), web)

    assert [s.source_ref for s in by_type(output, "github_stars")] == ["acme/a", "acme/b"]
    assert by_type(output, "github_stars_velocity") == []
    assert any("Requires authentication" in warning for warning in output.warnings)
    # after the first 401 it stops asking: the answer would be the same for every repository
    assert len(web.calls("api.github.com", "/repos/acme/a/stargazers")) == 1
    assert web.calls("api.github.com", "/repos/acme/b/stargazers") == []


def test_github_keeps_stars_when_velocity_hits_a_rate_limit() -> None:
    web = github_two_repos()
    limited = json_ok(
        {"message": "API rate limit exceeded"},
        status=403,
        headers={"X-RateLimit-Remaining": "0", "X-RateLimit-Reset": "99999999999"},
    )
    web.route("api.github.com", "/repos/acme/a/stargazers", limited)

    output = run(GitHubCollector(), target(github_repos=("acme/a", "acme/b")), web)

    assert len(by_type(output, "github_stars")) == 2
    assert by_type(output, "github_stars_velocity") == []
    assert any("rate limit exceeded" in warning for warning in output.warnings)
    assert web.calls("api.github.com", "/repos/acme/b/stargazers") == []


def test_github_repository_specific_velocity_failures_do_not_stop_other_repositories() -> None:
    web = github_two_repos()
    web.route(
        "api.github.com",
        "/repos/acme/a/stargazers",
        json_ok({"message": "pagination is limited for this resource"}, status=422),
    )
    web.route("api.github.com", "/repos/acme/b/stargazers", stargazer_pages({1: []}))

    output = run(GitHubCollector(), target(github_repos=("acme/a", "acme/b")), web)

    assert len(by_type(output, "github_stars")) == 2
    assert [s.source_ref for s in by_type(output, "github_stars_velocity")] == ["acme/b"]
    assert any("acme/a" in w and "pagination is limited" in w for w in output.warnings)


def test_github_flags_truncated_velocity_when_the_page_cap_is_hit() -> None:
    web = FakeWeb()
    web.route("api.github.com", "/repos/acme/engine", json_ok(repo_payload("acme/engine", 250)))
    pages = {3: [days_ago(3 - i * 0.01) for i in range(50)]}
    web.route("api.github.com", "/repos/acme/engine/stargazers", stargazer_pages(pages))

    output = run(GitHubCollector(max_pages=1), target(github_repos=("acme/engine",)), web)

    velocity = one(output, "github_stars_velocity")
    assert velocity.payload is not None
    assert velocity.payload["truncated"] is True
    assert velocity.value == 50.0
    assert any("lower bound" in warning for warning in output.warnings)


def test_github_zero_star_repository_has_zero_velocity_without_extra_requests() -> None:
    web = FakeWeb()
    web.route("api.github.com", "/repos/acme/new", json_ok(repo_payload("acme/new", 0)))

    output = run(GitHubCollector(), target(github_repos=("acme/new",)), web)

    assert one(output, "github_stars").value == 0.0
    assert one(output, "github_stars_velocity").value == 0.0
    assert web.calls("api.github.com", "/repos/acme/new/stargazers") == []


def test_github_velocity_is_normalised_to_a_weekly_rate() -> None:
    web = FakeWeb()
    web.route("api.github.com", "/repos/acme/engine", json_ok(repo_payload("acme/engine", 30)))
    web.route(
        "api.github.com",
        "/repos/acme/engine/stargazers",
        stargazer_pages({1: [days_ago(20 - i) for i in range(20)]}),  # 20 stars in 20 days
    )

    output = run(GitHubCollector(window_days=14), target(github_repos=("acme/engine",)), web)

    velocity = one(output, "github_stars_velocity")
    assert velocity.window_days == 14
    assert velocity.payload is not None
    assert velocity.payload["stars_in_window"] == 14  # stars 14 days ago or newer (cutoff incl.)
    assert velocity.value == pytest.approx(14 * 7 / 14)


def test_github_org_listing_excludes_forks_and_archived_and_takes_the_top_repos() -> None:
    web = FakeWeb()
    listing = [
        {"full_name": "acme/a", "stargazers_count": 100, "fork": False, "archived": False},
        {"full_name": "acme/forked", "stargazers_count": 999, "fork": True, "archived": False},
        {"full_name": "acme/old", "stargazers_count": 500, "fork": False, "archived": True},
        {"full_name": "acme/d", "stargazers_count": 300, "fork": False, "archived": False},
        {"full_name": "acme/e", "stargazers_count": 50, "fork": False, "archived": False},
    ]
    web.route("api.github.com", "/orgs/acme/repos", json_ok(listing))
    for name in ("a", "d"):
        web.route("api.github.com", f"/repos/acme/{name}/stargazers", stargazer_pages({1: []}))
    web.route("api.github.com", "/repos/acme/d/stargazers", stargazer_pages({3: [], 2: [], 1: []}))

    output = run(GitHubCollector(max_repos=2), target(github_org="acme"), web)

    assert [s.source_ref for s in by_type(output, "github_stars")] == ["acme/d", "acme/a"]
    assert [s.value for s in by_type(output, "github_stars")] == [300.0, 100.0]
    assert web.unmatched == []  # never touched the fork, the archived repo or the 5th repo


def test_github_org_falls_back_to_the_user_endpoint_and_reports_missing_accounts() -> None:
    web = FakeWeb()
    web.route(
        "api.github.com",
        "/users/solo/repos",
        json_ok([{"full_name": "solo/tool", "stargazers_count": 10}]),
    )
    web.route("api.github.com", "/repos/solo/tool/stargazers", stargazer_pages({1: []}))
    output = run(GitHubCollector(), target(github_org="solo"), web)
    assert one(output, "github_stars").source_ref == "solo/tool"

    with pytest.raises(CollectorError, match="not found"):
        run(GitHubCollector(), target(github_org="ghost"), FakeWeb())


def test_github_missing_repositories_become_warnings_unless_none_are_readable() -> None:
    web = FakeWeb()
    web.route("api.github.com", "/repos/acme/real", json_ok(repo_payload("acme/real", 5)))
    web.route("api.github.com", "/repos/acme/real/stargazers", stargazer_pages({1: []}))

    output = run(GitHubCollector(), target(github_repos=("acme/gone", "acme/real")), web)
    assert [s.source_ref for s in by_type(output, "github_stars")] == ["acme/real"]
    assert any("acme/gone" in warning for warning in output.warnings)

    with pytest.raises(CollectorError, match="no GitHub repositories"):
        run(GitHubCollector(), target(github_repos=("acme/gone",)), FakeWeb())


def test_github_rejects_unexpected_stargazer_payloads() -> None:
    web = FakeWeb()
    web.route("api.github.com", "/repos/acme/engine", json_ok(repo_payload("acme/engine", 5)))
    web.route("api.github.com", "/repos/acme/engine/stargazers", json_ok({"message": "nope"}))
    with pytest.raises(CollectorError, match="unexpected stargazers"):
        run(GitHubCollector(), target(github_repos=("acme/engine",)), web)


def test_github_applicability_and_validation() -> None:
    collector = GitHubCollector()
    assert collector.applies_to(target(github_org="acme"))
    assert collector.applies_to(target(github_repos=("a/b",)))
    assert not collector.applies_to(target())
    invalid: list[Callable[[], object]] = [
        lambda: GitHubCollector(max_repos=0),
        lambda: GitHubCollector(window_days=0),
        lambda: GitHubCollector(max_pages=0),
        lambda: GitHubCollector(per_page=101),
    ]
    for factory in invalid:
        with pytest.raises(ValueError):
            factory()


# --------------------------------------------------------------------------------------
# HuggingFace
# --------------------------------------------------------------------------------------


def hf_web() -> FakeWeb:
    web = FakeWeb()
    web.route("huggingface.co", "/api/models", text_ok(fixture_text("hf_models.json")))
    web.route("huggingface.co", "/api/datasets", text_ok(fixture_text("hf_datasets.json")))
    return web


def test_huggingface_collects_downloads_and_likes_for_models_and_datasets() -> None:
    web = hf_web()
    output = run(HuggingFaceCollector(), target(huggingface_org="meridian"), web)

    downloads = {s.source_ref: s.value for s in by_type(output, "hf_downloads")}
    likes = {s.source_ref: s.value for s in by_type(output, "hf_likes")}
    assert downloads == {
        "models/meridian/meridian-7b": 182000.0,
        "models/meridian/meridian-embed": 54000.0,
        "datasets/meridian/meridian-bench": 3100.0,
    }
    assert likes["models/meridian/meridian-7b"] == 412.0
    assert "models/meridian/no-stats-yet" not in downloads  # no stats -> no signal
    sample = by_type(output, "hf_downloads")[0]
    assert (sample.unit, sample.window_days, sample.source) == ("downloads/30d", 30, "huggingface")

    request = web.calls("huggingface.co", "/api/models")[0]
    assert request.url.params["author"] == "meridian"
    assert request.url.params["sort"] == "downloads"
    assert request.url.params["limit"] == "20"
    assert request.url.params.get_list("expand[]") == ["downloads", "likes"]


def test_huggingface_can_be_limited_to_models() -> None:
    web = hf_web()
    run(HuggingFaceCollector(kinds=("models",)), target(huggingface_org="meridian"), web)
    assert web.calls("huggingface.co", "/api/datasets") == []


def test_huggingface_empty_org_warns_and_unexpected_payload_fails() -> None:
    web = FakeWeb()
    web.route("huggingface.co", "/api/models", json_ok([]))
    web.route("huggingface.co", "/api/datasets", json_ok([]))
    output = run(HuggingFaceCollector(), target(huggingface_org="nobody"), web)
    assert output.signals == ()
    assert len(output.warnings) == 2

    bad = FakeWeb()
    bad.route("huggingface.co", "/api/models", json_ok({"error": "x"}))
    with pytest.raises(CollectorError, match="unexpected models listing"):
        run(HuggingFaceCollector(), target(huggingface_org="meridian"), bad)


def test_huggingface_applicability_and_validation() -> None:
    assert HuggingFaceCollector().applies_to(target(huggingface_org="x"))
    assert not HuggingFaceCollector().applies_to(target())
    for kwargs in ({"max_items": 0}, {"max_items": 101}, {"kinds": ()}, {"kinds": ("spaces",)}):
        with pytest.raises(ValueError):
            HuggingFaceCollector(**kwargs)


# --------------------------------------------------------------------------------------
# arXiv and OpenAlex
# --------------------------------------------------------------------------------------


def arxiv_web(*, citations: bool = True) -> FakeWeb:
    web = FakeWeb()
    web.route("export.arxiv.org", "/api/query", text_ok(fixture_text("arxiv_feed.xml")))
    if citations:
        web.route(
            "api.openalex.org",
            "/works/doi:10.48550/arXiv.2605.01234",
            json_ok({"id": "https://openalex.org/W1", "cited_by_count": 12}),
        )
        web.route("api.openalex.org", "/works/doi:10.48550/arXiv.2601.05678", status_only(404))
    return web


def test_parse_atom_extracts_entries_and_strips_versions() -> None:
    total, entries = parse_atom(fixture_text("arxiv_feed.xml"))
    assert total == 37
    assert [entry.arxiv_id for entry in entries] == ["2605.01234", "2601.05678", "hep-th/9901001"]
    assert entries[0].title == "Efficient Speculative Decoding at Scale"
    assert entries[0].published == datetime(2026, 5, 20, 17, 59, 59)


def test_parse_atom_ignores_the_error_entry_and_rejects_dtds_and_garbage() -> None:
    total, entries = parse_atom(fixture_text("arxiv_error_feed.xml"))
    assert (total, entries) == (1, [])
    with pytest.raises(CollectorError, match="DTD"):
        parse_atom(fixture_text("arxiv_doctype.xml"))
    with pytest.raises(CollectorError, match="malformed"):
        parse_atom("<feed><unclosed></feed>")


def test_arxiv_counts_recent_papers_and_sums_openalex_citations() -> None:
    web = arxiv_web()
    query = 'all:"Meridian Inference"'
    collector = ArxivCollector(openalex_mailto="me@example.com")
    output = run(collector, target(arxiv_queries=(query,)), web)

    papers = one(output, "arxiv_papers")
    assert papers.value == 2.0  # the 2024 paper is outside the 365-day window
    assert (papers.unit, papers.window_days, papers.source_ref) == ("papers/365d", 365, query)
    assert papers.payload is not None
    assert papers.payload["total_results"] == 37
    assert papers.payload["truncated"] is False
    assert [item["id"] for item in papers.payload["latest"]] == ["2605.01234", "2601.05678"]

    citations = one(output, "arxiv_citations")
    assert citations.value == 12.0
    assert citations.source == "arxiv"
    assert citations.payload == {
        "provider": "openalex",
        "papers_counted": 1,
        "papers_without_record": 1,
        "lookups_capped": False,
    }
    assert any("OpenAlex had no record" in warning for warning in output.warnings)

    request = web.calls("export.arxiv.org")[0]
    assert request.url.params["search_query"] == query
    assert request.url.params["sortBy"] == "submittedDate"
    assert request.url.params["sortOrder"] == "descending"
    assert web.calls("api.openalex.org")[0].url.params["mailto"] == "me@example.com"
    assert web.unmatched == []


def test_openalex_api_key_is_sent_only_when_configured() -> None:
    keyed = arxiv_web()
    run(
        ArxivCollector(openalex_api_key="oa-key", max_citation_lookups=1),
        target(arxiv_queries=("all:x",)),
        keyed,
    )
    assert keyed.calls("api.openalex.org")[0].url.params["api_key"] == "oa-key"

    plain = arxiv_web()
    run(ArxivCollector(max_citation_lookups=1), target(arxiv_queries=("all:x",)), plain)
    assert "api_key" not in plain.calls("api.openalex.org")[0].url.params


def test_arxiv_without_citation_lookups_makes_no_openalex_requests() -> None:
    web = arxiv_web(citations=False)
    output = run(ArxivCollector(citations=False), target(arxiv_queries=("all:x",)), web)
    assert [s.signal_type for s in output.signals] == ["arxiv_papers"]
    assert web.calls("api.openalex.org") == []


def test_arxiv_caps_citation_lookups() -> None:
    web = arxiv_web()
    output = run(ArxivCollector(max_citation_lookups=1), target(arxiv_queries=("all:x",)), web)
    assert len(web.calls("api.openalex.org")) == 1
    citations = one(output, "arxiv_citations")
    assert citations.payload is not None
    assert citations.payload["lookups_capped"] is True


def test_arxiv_with_no_recent_papers_reports_zero_and_skips_citations() -> None:
    web = arxiv_web(citations=False)
    output = run(ArxivCollector(window_days=10), target(arxiv_queries=("all:x",)), web)
    assert one(output, "arxiv_papers").value == 0.0
    assert by_type(output, "arxiv_citations") == []
    assert web.calls("api.openalex.org") == []


def test_arxiv_flags_a_lower_bound_when_every_returned_paper_is_recent() -> None:
    entries = "".join(
        f"<entry><id>http://arxiv.org/abs/2605.0000{i}v1</id>"
        f"<published>2026-05-0{i + 1}T00:00:00Z</published><title>T{i}</title></entry>"
        for i in range(3)
    )
    feed = (
        '<feed xmlns="http://www.w3.org/2005/Atom" '
        'xmlns:opensearch="http://a9.com/-/spec/opensearch/1.1/">'
        f"<opensearch:totalResults>900</opensearch:totalResults>{entries}</feed>"
    )
    web = FakeWeb()
    web.route("export.arxiv.org", "/api/query", text_ok(feed))
    output = run(ArxivCollector(max_results=3, citations=False), target(arxiv_queries=("q",)), web)
    papers = one(output, "arxiv_papers")
    assert papers.value == 3.0
    assert papers.payload is not None
    assert papers.payload["truncated"] is True
    assert any("lower bound" in warning for warning in output.warnings)


def test_arxiv_emits_one_set_of_signals_per_query() -> None:
    web = arxiv_web()
    queries = ("all:alpha", "all:beta")
    output = run(ArxivCollector(citations=False), target(arxiv_queries=queries), web)
    assert [s.source_ref for s in by_type(output, "arxiv_papers")] == list(queries)


def test_arxiv_applicability_and_validation() -> None:
    assert ArxivCollector().applies_to(target(arxiv_queries=("q",)))
    assert not ArxivCollector().applies_to(target())
    invalid: list[Callable[[], object]] = [
        lambda: ArxivCollector(window_days=0),
        lambda: ArxivCollector(max_results=0),
        lambda: ArxivCollector(max_results=2001),
        lambda: ArxivCollector(max_citation_lookups=-1),
    ]
    for factory in invalid:
        with pytest.raises(ValueError):
            factory()
    with pytest.raises(CollectorError, match="no arXiv queries"):
        run(ArxivCollector(), target(), FakeWeb())


# --------------------------------------------------------------------------------------
# SEC EDGAR Form D
# --------------------------------------------------------------------------------------

CIK_PATH = "/submissions/CIK0001234567.json"
ARCHIVE = "/Archives/edgar/data/1234567"


def sec_web() -> FakeWeb:
    web = FakeWeb()
    web.route("data.sec.gov", CIK_PATH, text_ok(fixture_text("sec_submissions.json")))
    web.route(
        "www.sec.gov",
        f"{ARCHIVE}/000123456726000002/primary_doc.xml",
        text_ok(fixture_text("sec_form_d_2026.xml")),
    )
    web.route(
        "www.sec.gov",
        f"{ARCHIVE}/000123456725000009/primary_doc.xml",
        text_ok(fixture_text("sec_form_d_2025_initial.xml")),
    )
    web.route(
        "www.sec.gov",
        f"{ARCHIVE}/000123456725000010/primary_doc.xml",
        text_ok(fixture_text("sec_form_d_2025_amendment.xml")),
    )
    return web


def test_parse_form_d_reads_the_namespaced_filing() -> None:
    form = parse_form_d(fixture_text("sec_form_d_2026.xml"))
    assert form.issuer == "Meridian Inference Labs, Inc."
    assert form.is_amendment is False
    assert form.first_sale == "2026-01-28"
    assert form.offering_amount == 25_000_000.0
    assert form.amount_sold == 18_500_000.0
    assert form.amount_remaining == 6_500_000.0
    assert form.investors == 14
    assert form.industry == "Other Technology"
    assert form.related_persons == 3


def test_parse_form_d_handles_commas_amendments_and_indefinite_amounts() -> None:
    initial = parse_form_d(fixture_text("sec_form_d_2025_initial.xml"))
    assert initial.offering_amount == 10_000_000.0  # "10,000,000"
    assert initial.related_persons == 0

    amendment = parse_form_d(fixture_text("sec_form_d_2025_amendment.xml"))
    assert amendment.is_amendment is True
    assert amendment.offering_amount is None  # "Indefinite"
    assert amendment.amount_sold == 6_500_000.0
    assert amendment.investors is None


def test_parse_form_d_rejects_dtds_and_garbage() -> None:
    with pytest.raises(CollectorError, match="DTD"):
        parse_form_d(fixture_text("arxiv_doctype.xml"))
    with pytest.raises(CollectorError, match="malformed"):
        parse_form_d("not xml at all")


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("1234567", ("0001234567", "1234567")),
        ("0001234567", ("0001234567", "1234567")),
        ("CIK0001234567", ("0001234567", "1234567")),
        ("  42 ", ("0000000042", "42")),
    ],
)
def test_normalise_cik(raw: str, expected: tuple[str, str]) -> None:
    assert normalise_cik(raw) == expected


@pytest.mark.parametrize("raw", ["", "abc", "0", "00000000000", "12345678901"])
def test_normalise_cik_rejects_invalid_values(raw: str) -> None:
    with pytest.raises(CollectorError, match="invalid SEC CIK"):
        normalise_cik(raw)


def test_sec_collects_form_d_filings_newest_first_and_skips_old_and_other_forms() -> None:
    web = sec_web()
    output = run(SecFormDCollector(), target(sec_cik="1234567"), web)

    signals = by_type(output, "sec_form_d")
    assert [s.source_ref for s in signals] == [
        "0001234567-26-000002",
        "0001234567-25-000010",
        "0001234567-25-000009",
    ]
    assert [s.value for s in signals] == [18_500_000.0, 6_500_000.0, 4_000_000.0]
    assert [s.observed_at for s in signals] == [
        datetime(2026, 2, 10),
        datetime(2025, 9, 30),
        datetime(2025, 9, 5),
    ]
    assert all(s.unit == "usd" and s.source == "sec_edgar" for s in signals)

    newest = signals[0].payload
    assert newest is not None
    assert newest["issuer"] == "Meridian Inference Labs, Inc."
    assert newest["date_of_first_sale"] == "2026-01-28"
    assert newest["investors"] == 14
    assert newest["is_amendment"] is False
    amendment = signals[1].payload
    assert amendment is not None
    assert amendment["is_amendment"] is True
    assert web.unmatched == []  # the 2020 filing and the CORRESP were never requested


def test_sec_respects_max_filings_and_lookback() -> None:
    output = run(SecFormDCollector(max_filings=1), target(sec_cik="1234567"), sec_web())
    assert [s.source_ref for s in output.signals] == ["0001234567-26-000002"]

    short = run(SecFormDCollector(lookback_days=200), target(sec_cik="1234567"), sec_web())
    assert [s.source_ref for s in short.signals] == ["0001234567-26-000002"]


def test_sec_tolerates_missing_malformed_and_amountless_filings() -> None:
    web = FakeWeb()
    web.route("data.sec.gov", CIK_PATH, text_ok(fixture_text("sec_submissions.json")))
    web.route(
        "www.sec.gov",
        f"{ARCHIVE}/000123456725000010/primary_doc.xml",
        text_ok("<edgarSubmission><submissionType>D</submissionType></edgarSubmission>"),
    )
    web.route("www.sec.gov", f"{ARCHIVE}/000123456725000009/primary_doc.xml", text_ok("<bad"))
    # 000123456726000002 is not routed at all -> 404
    output = run(SecFormDCollector(), target(sec_cik="1234567"), web)

    assert output.signals == ()
    joined = " | ".join(output.warnings)
    assert "primary_doc.xml not found" in joined
    assert "malformed" in joined
    assert "no numeric offering amount" in joined


def test_sec_uses_the_offering_amount_when_nothing_has_been_sold() -> None:
    xml = (
        "<edgarSubmission><submissionType>D</submissionType><offeringData>"
        "<offeringSalesAmounts><totalOfferingAmount>5000000</totalOfferingAmount>"
        "</offeringSalesAmounts></offeringData></edgarSubmission>"
    )
    submissions = {
        "filings": {
            "recent": {
                "accessionNumber": ["0001234567-26-000001"],
                "filingDate": ["2026-03-01"],
                "form": ["D"],
            }
        }
    }
    web = FakeWeb()
    web.route("data.sec.gov", CIK_PATH, json_ok(submissions))
    web.route("www.sec.gov", f"{ARCHIVE}/000123456726000001/primary_doc.xml", text_ok(xml))
    output = run(SecFormDCollector(), target(sec_cik="1234567"), web)
    assert [s.value for s in output.signals] == [5_000_000.0]


def test_sec_reports_unknown_ciks_unexpected_documents_and_no_filings() -> None:
    with pytest.raises(CollectorError, match="no submissions"):
        run(SecFormDCollector(), target(sec_cik="1234567"), FakeWeb())

    web = FakeWeb()
    web.route("data.sec.gov", CIK_PATH, json_ok({"unexpected": True}))
    with pytest.raises(CollectorError, match="unexpected SEC submissions"):
        run(SecFormDCollector(), target(sec_cik="1234567"), web)

    empty = FakeWeb()
    recent: dict[str, Any] = {"accessionNumber": [], "filingDate": [], "form": []}
    empty_doc: dict[str, Any] = {"filings": {"recent": recent}}
    empty.route("data.sec.gov", CIK_PATH, json_ok(empty_doc))
    output = run(SecFormDCollector(), target(sec_cik="1234567"), empty)
    assert output.signals == ()
    assert any("no Form D filings" in warning for warning in output.warnings)


def test_sec_applicability_and_validation() -> None:
    assert SecFormDCollector().applies_to(target(sec_cik="1234567"))
    assert not SecFormDCollector().applies_to(target())
    for kwargs in ({"max_filings": 0}, {"lookback_days": 0}):
        with pytest.raises(ValueError):
            SecFormDCollector(**kwargs)


# --------------------------------------------------------------------------------------
# Shared models
# --------------------------------------------------------------------------------------


def test_raw_signal_validation() -> None:
    base: dict[str, Any] = {
        "signal_type": "github_stars",
        "source": "github",
        "value": 1.0,
        "unit": "stars",
        "observed_at": NOW,
    }
    assert RawSignal(**base).source_ref == ""
    for override in (
        {"signal_type": "twitter_followers"},
        {"source": "twitter"},
        {"value": float("nan")},
        {"value": float("inf")},
        {"observed_at": NOW.astimezone()},
        {"window_days": 0},
    ):
        with pytest.raises(ValueError):
            RawSignal(**{**base, **override})


def test_payloads_survive_json_serialisation() -> None:
    web = sec_web()
    output = run(SecFormDCollector(), target(sec_cik="1234567"), web)
    for signal in output.signals:
        assert json.loads(json.dumps(signal.payload, default=str)) is not None
